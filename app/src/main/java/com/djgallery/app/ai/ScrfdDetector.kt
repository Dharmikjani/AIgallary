package com.djgallery.app.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure Kotlin InsightFace SCRFD (SCRFD-10G / SCRFD-2.5G, 5 keypoints) detector running on ONNX Runtime.
 * Supports disk-path loading to keep memory footprint lean on mobile devices.
 * Input: RGB [1, 3, 640, 640] normalized via (pixel - 127.5) / 128.0.
 */
class ScrfdDetector(
    private val env: OrtEnvironment,
    private val session: OrtSession
) : AutoCloseable {

    private val inputName: String = session.inputNames.first()

    constructor(
        env: OrtEnvironment,
        modelBytes: ByteArray
    ) : this(
        env = env,
        session = env.createSession(modelBytes, defaultOptions())
    )

    constructor(
        env: OrtEnvironment,
        modelPath: String
    ) : this(
        env = env,
        session = env.createSession(modelPath, defaultOptions())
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
        val shape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())

        val candidates = ArrayList<DetectedFace>()

        OnnxTensor.createTensor(env, tensorBuffer, shape).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { result ->
                val scoresByStride = HashMap<Int, FloatArray>()
                val bboxesByStride = HashMap<Int, FloatArray>()
                val kpsByStride = HashMap<Int, FloatArray>()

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
                    val arr = FloatArray(fb.remaining())
                    fb.get(arr)
                    when (cols) {
                        1 -> scoresByStride[stride] = arr
                        4 -> bboxesByStride[stride] = arr
                        10 -> kpsByStride[stride] = arr
                    }
                }

                for (stride in STRIDES) {
                    val scores = scoresByStride[stride] ?: continue
                    val bboxes = bboxesByStride[stride] ?: continue
                    val kps = kpsByStride[stride] ?: continue
                    val featW = INPUT_SIZE / stride
                    val featH = INPUT_SIZE / stride

                    for (y in 0 until featH) {
                        val cy = (y * stride).toFloat()
                        for (x in 0 until featW) {
                            val cx = (x * stride).toFloat()
                            val baseCellIdx = (y * featW + x) * NUM_ANCHORS
                            for (a in 0 until NUM_ANCHORS) {
                                val idx = baseCellIdx + a
                                val score = scores[idx]
                                if (score < scoreThreshold) continue

                                val bOff = idx * 4
                                val x1 = ((cx - bboxes[bOff] * stride) / detScale).coerceIn(0f, image.width.toFloat())
                                val y1 = ((cy - bboxes[bOff + 1] * stride) / detScale).coerceIn(0f, image.height.toFloat())
                                val x2 = ((cx + bboxes[bOff + 2] * stride) / detScale).coerceIn(0f, image.width.toFloat())
                                val y2 = ((cy + bboxes[bOff + 3] * stride) / detScale).coerceIn(0f, image.height.toFloat())
                                if (x2 <= x1 + 2f || y2 <= y1 + 2f) continue

                                val kOff = idx * 10
                                val points = ArrayList<FacePoint>(5)
                                for (k in 0 until 5) {
                                    val kx = (cx + kps[kOff + k * 2] * stride) / detScale
                                    val ky = (cy + kps[kOff + k * 2 + 1] * stride) / detScale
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
        val planeSize = INPUT_SIZE * INPUT_SIZE
        val data = FloatArray(3 * planeSize) { -127.5f / 128.0f }

        val src = image.argbPixels
        val srcW = image.width
        val srcH = image.height
        val xRatio = srcW.toFloat() / scaledW
        val yRatio = srcH.toFloat() / scaledH

        for (dy in 0 until scaledH) {
            val sy = (dy * yRatio).toInt().coerceIn(0, srcH - 1)
            val srcRow = sy * srcW
            val dstRow = dy * INPUT_SIZE
            for (dx in 0 until scaledW) {
                val sx = (dx * xRatio).toInt().coerceIn(0, srcW - 1)
                val pixel = src[srcRow + sx]
                val r = ((pixel ushr 16) and 0xFF)
                val g = ((pixel ushr 8) and 0xFF)
                val b = (pixel and 0xFF)

                val dstIdx = dstRow + dx
                data[dstIdx] = (r - 127.5f) / 128.0f
                data[planeSize + dstIdx] = (g - 127.5f) / 128.0f
                data[2 * planeSize + dstIdx] = (b - 127.5f) / 128.0f
            }
        }
        return FloatBuffer.wrap(data)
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
        private val STRIDES = intArrayOf(8, 16, 32)

        private fun defaultOptions(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
    }
}
