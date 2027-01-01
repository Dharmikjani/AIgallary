package com.djgallery.app.ui.components

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import coil.size.Size
import coil.transform.Transformation
import kotlin.math.max
import kotlin.math.min

/**
 * Coil Transformation that crops a normalized face bounding box with comfortable headshot padding
 * so Person avatars always show a clean, centered portrait rather than the full photo.
 */
class FaceCropTransformation(
    private val leftNorm: Float,
    private val topNorm: Float,
    private val rightNorm: Float,
    private val bottomNorm: Float,
    private val paddingFactor: Float = 0.45f
) : Transformation {

    override val cacheKey: String =
        "face_crop_${(leftNorm * 1000).toInt()}_${(topNorm * 1000).toInt()}_${(rightNorm * 1000).toInt()}_${(bottomNorm * 1000).toInt()}_${(paddingFactor * 1000).toInt()}"

    override suspend fun transform(input: Bitmap, size: Size): Bitmap {
        val w = input.width
        val h = input.height
        if (w <= 0 || h <= 0) return input

        val boxW = max(1f, (rightNorm - leftNorm) * w)
        val boxH = max(1f, (bottomNorm - topNorm) * h)
        val cx = ((leftNorm + rightNorm) * 0.5f) * w
        val cy = ((topNorm + bottomNorm) * 0.5f) * h - boxH * 0.04f

        val cropSide = min(max(boxW, boxH) * (1f + paddingFactor * 2f), min(w, h).toFloat()).coerceAtLeast(1f)
        val half = cropSide * 0.5f

        val srcLeft = (cx - half).coerceIn(0f, max(0f, w - cropSide)).toInt()
        val srcTop = (cy - half).coerceIn(0f, max(0f, h - cropSide)).toInt()
        val srcRight = (srcLeft + cropSide.toInt()).coerceIn(srcLeft + 1, w)
        val srcBottom = (srcTop + cropSide.toInt()).coerceIn(srcTop + 1, h)

        val outSize = 256
        val output = Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(
            input,
            Rect(srcLeft, srcTop, srcRight, srcBottom),
            Rect(0, 0, outSize, outSize),
            paint
        )
        return output
    }
}
