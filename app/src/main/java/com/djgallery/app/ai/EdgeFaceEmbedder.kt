package com.djgallery.app.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.sqrt

/**
 * 512-D L2-normalized face embedding extractor running on ONNX Runtime.
 * Supports:
 * - Disk-path loading (avoids ~250 MB Java heap spikes for large models like AdaFace IR-101)
 * - RGB (InsightFace / EdgeFace) or BGR (AdaFace) channel order
 * - Horizontal Flip TTA (averages normal + mirrored embedding before L2 normalization)
 */
class EdgeFaceEmbedder(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val useBgr: Boolean = false,
    private val enableFlipTta: Boolean = true
) : AutoCloseable {

    private val inputName: String = session.inputNames.first()

    constructor(
        env: OrtEnvironment,
        modelBytes: ByteArray,
        useBgr: Boolean = false,
        enableFlipTta: Boolean = false
    ) : this(
        env = env,
        session = env.createSession(modelBytes, defaultOptions()),
        useBgr = useBgr,
        enableFlipTta = enableFlipTta
    )

    constructor(
        env: OrtEnvironment,
        modelPath: String,
        useBgr: Boolean = true,
        enableFlipTta: Boolean = true
    ) : this(
        env = env,
        session = env.createSession(modelPath, defaultOptions()),
        useBgr = useBgr,
        enableFlipTta = enableFlipTta
    )

    fun embed(alignedFace: RgbImageBuffer): FloatArray {
        require(alignedFace.width == FaceAligner.ALIGNED_SIZE && alignedFace.height == FaceAligner.ALIGNED_SIZE) {
            "Expected ${FaceAligner.ALIGNED_SIZE}x${FaceAligner.ALIGNED_SIZE} aligned face"
        }
        val orig = runSingle(alignedFace, flipHorizontal = false)
        if (!enableFlipTta) {
            return l2Normalize(orig)
        }
        val flipped = runSingle(alignedFace, flipHorizontal = true)
        val combined = FloatArray(orig.size) { i -> orig[i] + flipped[i] }
        return l2Normalize(combined)
    }

    private fun runSingle(alignedFace: RgbImageBuffer, flipHorizontal: Boolean): FloatArray {
        val size = FaceAligner.ALIGNED_SIZE
        val planeSize = size * size
        val data = FloatArray(3 * planeSize)
        val pixels = alignedFace.argbPixels

        for (y in 0 until size) {
            val row = y * size
            for (x in 0 until size) {
                val srcX = if (flipHorizontal) (size - 1 - x) else x
                val p = pixels[row + srcX]
                val r = (p ushr 16) and 0xFF
                val g = (p ushr 8) and 0xFF
                val b = p and 0xFF
                val dstIdx = row + x
                if (useBgr) {
                    data[dstIdx] = (b / 127.5f) - 1.0f
                    data[planeSize + dstIdx] = (g / 127.5f) - 1.0f
                    data[2 * planeSize + dstIdx] = (r / 127.5f) - 1.0f
                } else {
                    data[dstIdx] = (r / 127.5f) - 1.0f
                    data[planeSize + dstIdx] = (g / 127.5f) - 1.0f
                    data[2 * planeSize + dstIdx] = (b / 127.5f) - 1.0f
                }
            }
        }

        val shape = longArrayOf(1L, 3L, size.toLong(), size.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { result ->
                val outTensor = result[0] as OnnxTensor
                val fb = outTensor.floatBuffer
                val raw = FloatArray(fb.remaining())
                fb.get(raw)
                return l2Normalize(raw)
            }
        }
    }

    override fun close() {
        session.close()
    }

    companion object {
        private fun defaultOptions(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

        fun l2Normalize(vec: FloatArray): FloatArray {
            var sumSq = 0.0
            for (v in vec) sumSq += v * v
            val norm = sqrt(sumSq).toFloat()
            if (norm < 1e-8f) return vec
            return FloatArray(vec.size) { i -> vec[i] / norm }
        }

        fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
            val n = minOf(a.size, b.size)
            var dot = 0f
            for (i in 0 until n) {
                dot += a[i] * b[i]
            }
            return dot
        }
    }
}
