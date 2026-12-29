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
    private val planeSize: Int = FaceAligner.ALIGNED_SIZE * FaceAligner.ALIGNED_SIZE
    private val inputData: FloatArray = FloatArray(3 * planeSize)
    private val inputBuffer: FloatBuffer = FloatBuffer.wrap(inputData)
    private val inputShape: LongArray = longArrayOf(
        1L, 3L, FaceAligner.ALIGNED_SIZE.toLong(), FaceAligner.ALIGNED_SIZE.toLong()
    )

    constructor(
        env: OrtEnvironment,
        modelBytes: ByteArray,
        useBgr: Boolean = false,
        enableFlipTta: Boolean = false
    ) : this(
        env = env,
        session = OnnxSessionConfig.createSession(env, modelBytes),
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
        session = OnnxSessionConfig.createSession(env, modelPath),
        useBgr = useBgr,
        enableFlipTta = enableFlipTta
    )

    fun embed(alignedFace: RgbImageBuffer, useFlipTta: Boolean? = null): FloatArray {
        require(alignedFace.width == FaceAligner.ALIGNED_SIZE && alignedFace.height == FaceAligner.ALIGNED_SIZE) {
            "Expected ${FaceAligner.ALIGNED_SIZE}x${FaceAligner.ALIGNED_SIZE} aligned face"
        }
        val orig = runSingle(alignedFace, flipHorizontal = false)
        val doFlip = useFlipTta ?: enableFlipTta
        if (!doFlip) {
            return orig
        }
        val flipped = runSingle(alignedFace, flipHorizontal = true)
        for (i in orig.indices) orig[i] += flipped[i]
        return l2NormalizeInPlace(orig)
    }

    private fun runSingle(alignedFace: RgbImageBuffer, flipHorizontal: Boolean): FloatArray {
        val size = FaceAligner.ALIGNED_SIZE
        val pSize = planeSize
        val pSize2 = pSize * 2
        val data = inputData
        val pixels = alignedFace.argbPixels
        val lut = NORM_LUT

        for (y in 0 until size) {
            val row = y * size
            for (x in 0 until size) {
                val srcX = if (flipHorizontal) (size - 1 - x) else x
                val p = pixels[row + srcX]
                val dstIdx = row + x
                if (useBgr) {
                    data[dstIdx] = lut[p and 0xFF]
                    data[pSize + dstIdx] = lut[(p ushr 8) and 0xFF]
                    data[pSize2 + dstIdx] = lut[(p ushr 16) and 0xFF]
                } else {
                    data[dstIdx] = lut[(p ushr 16) and 0xFF]
                    data[pSize + dstIdx] = lut[(p ushr 8) and 0xFF]
                    data[pSize2 + dstIdx] = lut[p and 0xFF]
                }
            }
        }

        inputBuffer.clear()
        OnnxTensor.createTensor(env, inputBuffer, inputShape).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { result ->
                val outTensor = result[0] as OnnxTensor
                val fb = outTensor.floatBuffer
                val raw = FloatArray(fb.remaining())
                fb.get(raw)
                return l2NormalizeInPlace(raw)
            }
        }
    }

    override fun close() {
        session.close()
    }

    companion object {
        private val NORM_LUT = FloatArray(256) { i -> (i / 127.5f) - 1.0f }

        fun l2Normalize(vec: FloatArray): FloatArray {
            val copy = vec.copyOf()
            return l2NormalizeInPlace(copy)
        }

        private fun l2NormalizeInPlace(vec: FloatArray): FloatArray {
            var sumSq = 0.0
            for (v in vec) sumSq += v * v
            val norm = sqrt(sumSq).toFloat()
            if (norm < 1e-8f) return vec
            val inv = 1f / norm
            for (i in vec.indices) vec[i] *= inv
            return vec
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
