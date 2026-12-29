package com.djgallery.app.ai

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure Kotlin 2D similarity alignment (4-DOF: scale, rotation, tx, ty) matching
 * InsightFace's 112x112 ArcFace 5-point reference template, plus face quality scoring.
 */
object FaceAligner {
    const val ALIGNED_SIZE = 112

    // Standard InsightFace ArcFace 112x112 5-point destination landmarks
    private val ARCFACE_DST_X = floatArrayOf(38.2946f, 73.5318f, 56.0252f, 41.5493f, 70.7299f)
    private val ARCFACE_DST_Y = floatArrayOf(51.6963f, 51.5014f, 71.7366f, 92.3655f, 92.2041f)

    fun alignFace(image: RgbImageBuffer, keypointsPx: List<FacePoint>): RgbImageBuffer {
        require(keypointsPx.size == 5) { "Expected 5 facial keypoints, got ${keypointsPx.size}" }

        var meanSx = 0.0
        var meanSy = 0.0
        var meanDx = 0.0
        var meanDy = 0.0
        for (i in 0 until 5) {
            meanSx += keypointsPx[i].x
            meanSy += keypointsPx[i].y
            meanDx += ARCFACE_DST_X[i]
            meanDy += ARCFACE_DST_Y[i]
        }
        meanSx /= 5.0
        meanSy /= 5.0
        meanDx /= 5.0
        meanDy /= 5.0

        var varS = 0.0
        var numA = 0.0
        var numB = 0.0
        for (i in 0 until 5) {
            val csx = keypointsPx[i].x - meanSx
            val csy = keypointsPx[i].y - meanSy
            val cdx = ARCFACE_DST_X[i] - meanDx
            val cdy = ARCFACE_DST_Y[i] - meanDy
            varS += csx * csx + csy * csy
            numA += cdx * csx + cdy * csy
            numB += cdy * csx - cdx * csy
        }

        if (!varS.isFinite() || varS < 1e-6) {
            return cropSimpleBox(image, 0f, 0f, image.width.toFloat(), image.height.toFloat())
        }

        val a = numA / varS
        val b = numB / varS
        val det = a * a + b * b
        if (det < 1e-8) {
            return cropSimpleBox(image, 0f, 0f, image.width.toFloat(), image.height.toFloat())
        }

        val tx = meanDx - (a * meanSx - b * meanSy)
        val ty = meanDy - (b * meanSx + a * meanSy)
        val invA = a / det
        val invB = b / det

        val outPixels = IntArray(ALIGNED_SIZE * ALIGNED_SIZE)
        val srcW = image.width
        val srcH = image.height
        val src = image.argbPixels

        for (dy in 0 until ALIGNED_SIZE) {
            val dyc = dy - ty
            for (dx in 0 until ALIGNED_SIZE) {
                val dxc = dx - tx
                val sx = (invA * dxc + invB * dyc).toFloat()
                val sy = (-invB * dxc + invA * dyc).toFloat()
                outPixels[dy * ALIGNED_SIZE + dx] = sampleBilinear(src, srcW, srcH, sx, sy)
            }
        }
        return RgbImageBuffer(ALIGNED_SIZE, ALIGNED_SIZE, outPixels)
    }

    /**
     * Fallback crop for manual user-drawn bounding boxes without 5 detected landmarks.
     * Adds slight padding around the box to approximate ArcFace framing.
     */
    fun cropSimpleBox(
        image: RgbImageBuffer,
        leftPx: Float,
        topPx: Float,
        rightPx: Float,
        bottomPx: Float
    ): RgbImageBuffer {
        val boxW = max(8f, rightPx - leftPx)
        val boxH = max(8f, bottomPx - topPx)
        val cx = (leftPx + rightPx) * 0.5f
        val cy = (topPx + bottomPx) * 0.5f
        val side = max(boxW, boxH) * 1.15f
        val x0 = cx - side * 0.5f
        val y0 = cy - side * 0.5f

        val outPixels = IntArray(ALIGNED_SIZE * ALIGNED_SIZE)
        val step = side / ALIGNED_SIZE.toFloat()
        for (dy in 0 until ALIGNED_SIZE) {
            val sy = y0 + (dy + 0.5f) * step
            for (dx in 0 until ALIGNED_SIZE) {
                val sx = x0 + (dx + 0.5f) * step
                outPixels[dy * ALIGNED_SIZE + dx] = sampleBilinear(image.argbPixels, image.width, image.height, sx, sy)
            }
        }
        return RgbImageBuffer(ALIGNED_SIZE, ALIGNED_SIZE, outPixels)
    }

    fun computeQualityScore(
        alignedFace: RgbImageBuffer,
        faceWidthPx: Float,
        faceHeightPx: Float,
        detScore: Float,
        keypointsPx: List<FacePoint>?,
        precomputedSharpness: Float? = null
    ): Float {
        // 1. Face resolution component (penalize tiny faces < 32px)
        val minDim = min(faceWidthPx, faceHeightPx)
        val sizeScore = ((minDim - 20f) / 76f).coerceIn(0f, 1f)

        // 2. Laplacian variance sharpness score on central region of 112x112 aligned crop
        val sharpnessScore = precomputedSharpness ?: computeLaplacianSharpness(alignedFace)

        // 3. Frontal symmetry check using eye-to-nose horizontal balance
        val poseScore = if (keypointsPx != null && keypointsPx.size == 5) {
            val le = keypointsPx[0]
            val re = keypointsPx[1]
            val nose = keypointsPx[2]
            val eyeDist = max(1f, abs(re.x - le.x))
            val dLeft = abs(nose.x - le.x)
            val dRight = abs(re.x - nose.x)
            val ratio = min(dLeft, dRight) / max(1f, max(dLeft, dRight))
            val eyeSlope = abs(re.y - le.y) / eyeDist
            ((ratio * 0.8f) + ((1f - eyeSlope.coerceIn(0f, 1f)) * 0.2f)).coerceIn(0.2f, 1f)
        } else {
            0.7f
        }

        val detNorm = ((detScore - 0.35f) / 0.60f).coerceIn(0f, 1f)
        return (detNorm * 0.30f + sizeScore * 0.30f + sharpnessScore * 0.25f + poseScore * 0.15f)
            .coerceIn(0f, 1f)
    }

    internal fun computeLaplacianSharpness(face: RgbImageBuffer): Float {
        val w = face.width
        val h = face.height
        val pixels = face.argbPixels
        val luma = FloatArray(w * h)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        // Evaluate central crop [16..96] to avoid edge border padding artifacts
        val xStart = 16
        val xEnd = w - 16
        val yStart = 16
        val yEnd = h - 16
        for (y in yStart until yEnd) {
            val row = y * w
            for (x in xStart until xEnd) {
                val idx = row + x
                val lap = 4f * luma[idx] - luma[idx - 1] - luma[idx + 1] - luma[idx - w] - luma[idx + w]
                sum += lap
                sumSq += lap * lap
                count++
            }
        }
        if (count == 0) return 0f
        val mean = sum / count
        val variance = (sumSq / count) - (mean * mean)
        // Typical crisp 112x112 face Laplacian variance is ~250..1200+; blurry < 80
        return (variance / 400.0).toFloat().coerceIn(0f, 1f)
    }

    private fun sampleBilinear(src: IntArray, w: Int, h: Int, fx: Float, fy: Float): Int {
        if (fx < 0f || fy < 0f || fx >= w - 1 || fy >= h - 1) {
            val cx = fx.roundToInt().coerceIn(0, w - 1)
            val cy = fy.roundToInt().coerceIn(0, h - 1)
            return if (fx < -1f || fy < -1f || fx > w || fy > h) 0xFF000000.toInt() else src[cy * w + cx]
        }
        val x0 = fx.toInt()
        val y0 = fy.toInt()
        val x1 = min(x0 + 1, w - 1)
        val y1 = min(y0 + 1, h - 1)
        val dx = fx - x0
        val dy = fy - y0

        val p00 = src[y0 * w + x0]
        val p10 = src[y0 * w + x1]
        val p01 = src[y1 * w + x0]
        val p11 = src[y1 * w + x1]

        val w00 = (1f - dx) * (1f - dy)
        val w10 = dx * (1f - dy)
        val w01 = (1f - dx) * dy
        val w11 = dx * dy

        val r = (((p00 ushr 16) and 0xFF) * w00 + ((p10 ushr 16) and 0xFF) * w10 +
            ((p01 ushr 16) and 0xFF) * w01 + ((p11 ushr 16) and 0xFF) * w11).roundToInt().coerceIn(0, 255)
        val g = (((p00 ushr 8) and 0xFF) * w00 + ((p10 ushr 8) and 0xFF) * w10 +
            ((p01 ushr 8) and 0xFF) * w01 + ((p11 ushr 8) and 0xFF) * w11).roundToInt().coerceIn(0, 255)
        val b = ((p00 and 0xFF) * w00 + (p10 and 0xFF) * w10 +
            (p01 and 0xFF) * w01 + (p11 and 0xFF) * w11).roundToInt().coerceIn(0, 255)

        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }
}
