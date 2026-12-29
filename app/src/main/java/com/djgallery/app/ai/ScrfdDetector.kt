package com.djgallery.app.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.util.Arrays
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure Kotlin InsightFace SCRFD (SCRFD-10G / SCRFD-2.5G, 5 keypoints) detector running on ONNX Runtime.
 * Supports disk-path loading to keep memory footprint lean on mobile devices.
 * Reuses pre-allocated input/output buffers to eliminate GC churn; callers must serialize access.
 * Input: RGB [1, 3, 640, 640] normalized via (pixel - 127.5) / 128.0.
 */
class ScrfdDetector(
    private val env: OrtEnvironment,
    private val session: OrtSession
) : AutoCloseable {

    private val inputName: String = session.inputNames.first()
    private val planeSize: Int = INPUT_SIZE * INPUT_SIZE
    private val inputData: FloatArray = FloatArray(3 * planeSize)
    private val inputBuffer: FloatBuffer = FloatBuffer.wrap(inputData)
    private val inputShape: LongArray = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
    private val xIndexCache: IntArray = IntArray(INPUT_SIZE)
    private var lastScaledW: Int = -1
    private var lastScaledH: Int = -1

    private val scoresByStride = HashMap<Int, FloatArray>(4)
    private val bboxesByStride = HashMap<Int, FloatArray>(4)
    private val kpsByStride = HashMap<Int, FloatArray>(4)

    constructor(
        env: OrtEnvironment,
        modelBytes: ByteArray
    ) : this(
        env = env,
        session = OnnxSessionConfig.createSession(env, modelBytes)
    )

    constructor(
        env: OrtEnvironment,
        modelPath: String
    ) : this(
        env = env,
        session = OnnxSessionConfig.createSession(env, modelPath)
    )

    fun detect(
        image: RgbImageBuffer,
        scoreThreshold: Float = 0.45f,
        nmsThreshold: Float = 0.40f
    ): List<DetectedFace> {
        if (image.width <= 0 || image.height <= 0) return emptyList()

        val detScale = min(INPUT_SIZE.toFloat() / image.width, INPUT_SIZE.toFloat() / image.height)
        val scaledW = max(1, (image.width * detScale).roundToInt().coerceAtMost(INPUT_SIZE))
        val scaledH = max(1, (image.height * detScale).roundToInt().coerceAtMost(INPUT_SIZE))

        val tensorBuffer = buildInputTensor(image, scaledW, scaledH)

        val candidates = ArrayList<DetectedFace>()

        OnnxTensor.createTensor(env, tensorBuffer, inputShape).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { result ->
                var foundMask = 0

                for (entry in result) {
                    val tensor = entry.value as? OnnxTensor ?: continue
                    val info = tensor.info
                    val tensorShape = info.shape
                    if (tensorShape.size < 2) continue
                    val rows = tensorShape[tensorShape.size - 2].toInt()
                    val cols = tensorShape[tensorShape.size - 1].toInt()
                    val stride = when (rows) {
                        12800 -> 8
                        3200 -> 16
                        800 -> 32
                        else -> continue
                    }
                    val fb = tensor.floatBuffer
                    val len = fb.remaining()
                    val targetMap = when (cols) {
                        1 -> scoresByStride
                        4 -> bboxesByStride
                        10 -> kpsByStride
                        else -> continue
                    }
                    var arr = targetMap[stride]
                    if (arr == null || arr.size != len) {
                        arr = FloatArray(len)
                        targetMap[stride] = arr
                    }
                    fb.get(arr, 0, len)
                    foundMask = foundMask or when (stride) {
                        8 -> 1
                        16 -> 2
                        32 -> 4
                        else -> 0
                    }
                }

                for (stride in STRIDES) {
                    val bit = when (stride) {
                        8 -> 1
                        16 -> 2
                        32 -> 4
                        else -> 0
                    }
                    if ((foundMask and bit) == 0) continue
                    val scores = scoresByStride[stride] ?: continue
                    val bboxes = bboxesByStride[stride] ?: continue
                    val kps = kpsByStride[stride] ?: continue
                    val featW = INPUT_SIZE / stride
                    val featH = INPUT_SIZE / stride
                    val invScale = 1f / detScale
                    val strideF = stride.toFloat()
                    val imgW = image.width.toFloat()
                    val imgH = image.height.toFloat()

                    for (y in 0 until featH) {
                        val cy = y * strideF
                        for (x in 0 until featW) {
                            val cx = x * strideF
                            val baseCellIdx = (y * featW + x) * NUM_ANCHORS
                            for (a in 0 until NUM_ANCHORS) {
                                val idx = baseCellIdx + a
                                val score = scores[idx]
                                if (score < scoreThreshold) continue

                                val bOff = idx * 4
                                val x1 = ((cx - bboxes[bOff] * strideF) * invScale).coerceIn(0f, imgW)
                                val y1 = ((cy - bboxes[bOff + 1] * strideF) * invScale).coerceIn(0f, imgH)
                                val x2 = ((cx + bboxes[bOff + 2] * strideF) * invScale).coerceIn(0f, imgW)
                                val y2 = ((cy + bboxes[bOff + 3] * strideF) * invScale).coerceIn(0f, imgH)
                                if (x2 <= x1 + 2f || y2 <= y1 + 2f) continue

                                val kOff = idx * 10
                                val points = ArrayList<FacePoint>(5)
                                for (k in 0 until 5) {
                                    val kx = (cx + kps[kOff + k * 2] * strideF) * invScale
                                    val ky = (cy + kps[kOff + k * 2 + 1] * strideF) * invScale
                                    points.add(FacePoint(kx, ky))
                                }

                                candidates.add(
                                    DetectedFace(
                                        left = x1,
                                        top = y1,
                                        right = x2,
                                        bottom = y2,
                                        score = score,
                                        keypoints = points
                                    )
                                )
                            }
                        }
                    }
                }
            }
        }

        return applyNms(candidates, nmsThreshold)
    }

    private fun buildInputTensor(image: RgbImageBuffer, scaledW: Int, scaledH: Int): FloatBuffer {
        if (scaledW != lastScaledW || scaledH != lastScaledH) {
            Arrays.fill(inputData, PAD_VALUE)
            lastScaledW = scaledW
            lastScaledH = scaledH
        }

        val src = image.argbPixels
        val srcW = image.width
        val srcH = image.height
        val xRatio = srcW.toFloat() / scaledW
        val yRatio = srcH.toFloat() / scaledH
        val maxSrcX = srcW - 1
        val maxSrcY = srcH - 1
        val lut = NORM_LUT
        val dst = inputData
        val pSize = planeSize
        val pSize2 = planeSize * 2

        for (dx in 0 until scaledW) {
            val sx = (dx * xRatio).toInt()
            xIndexCache[dx] = if (sx > maxSrcX) maxSrcX else sx
        }

        for (dy in 0 until scaledH) {
            val syRaw = (dy * yRatio).toInt()
            val sy = if (syRaw > maxSrcY) maxSrcY else syRaw
            val srcRow = sy * srcW
            val dstRow = dy * INPUT_SIZE
            for (dx in 0 until scaledW) {
                val pixel = src[srcRow + xIndexCache[dx]]
                val dstIdx = dstRow + dx
                dst[dstIdx] = lut[(pixel ushr 16) and 0xFF]
                dst[pSize + dstIdx] = lut[(pixel ushr 8) and 0xFF]
                dst[pSize2 + dstIdx] = lut[pixel and 0xFF]
            }
        }
        inputBuffer.clear()
        return inputBuffer
    }

    private fun applyNms(boxes: List<DetectedFace>, iouThreshold: Float): List<DetectedFace> {
        if (boxes.size <= 1) return boxes
        val sorted = boxes.sortedByDescending { it.score }
        val suppressed = BooleanArray(sorted.size)
        val kept = ArrayList<DetectedFace>(sorted.size)

        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val a = sorted[i]
            kept.add(a)
            for (j in (i + 1) until sorted.size) {
                if (suppressed[j]) continue
                if (iou(a, sorted[j]) > iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return kept
    }

    private fun iou(a: DetectedFace, b: DetectedFace): Float {
        val ix1 = max(a.left, b.left)
        val iy1 = max(a.top, b.top)
        val ix2 = min(a.right, b.right)
        val iy2 = min(a.bottom, b.bottom)
        val iw = max(0f, ix2 - ix1)
        val ih = max(0f, iy2 - iy1)
        val inter = iw * ih
        if (inter <= 0f) return 0f
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        return inter / max(1e-6f, areaA + areaB - inter)
    }

    override fun close() {
        session.close()
    }

    companion object {
        const val INPUT_SIZE = 640
        private const val NUM_ANCHORS = 2
        private const val PAD_VALUE = -127.5f / 128.0f
        private val STRIDES = intArrayOf(8, 16, 32)
        private val NORM_LUT = FloatArray(256) { i -> (i - 127.5f) / 128.0f }
    }
}
