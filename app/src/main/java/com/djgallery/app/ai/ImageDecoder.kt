package com.djgallery.app.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import android.graphics.ImageDecoder as PlatformImageDecoder
import android.graphics.Matrix
import android.net.Uri
import android.os.Build
import androidx.exifinterface.media.ExifInterface
import kotlin.math.max
import kotlin.math.roundToInt

object ImageDecoder {
    /**
     * Safely decodes an image URI downscaled to [maxDim] px with EXIF orientation applied,
     * catching unreadable/corrupted/restricted URIs so one bad file never stalls the scan.
     */
    fun decodeScaledRgb(context: Context, uriString: String, maxDim: Int = 1024): RgbImageBuffer? {
        val uri = Uri.parse(uriString)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            decodeViaPlatformDecoder(context, uri, maxDim)?.let { return it }
        }
        return decodeViaBitmapFactory(context, uri, maxDim)
    }

    /** Single-pass native decode (bounds + resize + EXIF orientation + HEIF) on Android 9+ (API 28+). */
    private fun decodeViaPlatformDecoder(context: Context, uri: Uri, maxDim: Int): RgbImageBuffer? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return null
        var bitmap: Bitmap? = null
        return try {
            val source = PlatformImageDecoder.createSource(context.contentResolver, uri)
            bitmap = PlatformImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = PlatformImageDecoder.ALLOCATOR_SOFTWARE
                decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                val iw = info.size.width
                val ih = info.size.height
                val maxSide = max(iw, ih)
                if (maxSide > maxDim && maxSide > 0) {
                    val scale = maxDim.toFloat() / maxSide.toFloat()
                    decoder.setTargetSize(
                        (iw * scale).roundToInt().coerceAtLeast(1),
                        (ih * scale).roundToInt().coerceAtLeast(1)
                    )
                }
            }
            val w = bitmap.width
            val h = bitmap.height
            if (w <= 0 || h <= 0) return null
            val pixels = IntArray(w * h)
            bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
            RgbImageBuffer(w, h, pixels)
        } catch (_: Throwable) {
            null
        } finally {
            if (bitmap != null && !bitmap.isRecycled) {
                bitmap.recycle()
            }
        }
    }

    private fun decodeViaBitmapFactory(context: Context, uri: Uri, maxDim: Int): RgbImageBuffer? {
        var decoded: Bitmap? = null
        var oriented: Bitmap? = null
        return try {
            val resolver = context.contentResolver

            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            val boundsStream = resolver.openInputStream(uri) ?: return null
            boundsStream.use { stream ->
                BitmapFactory.decodeStream(stream, null, bounds)
            }

            val rawW = bounds.outWidth
            val rawH = bounds.outHeight
            if (rawW <= 0 || rawH <= 0) return null

            var sampleSize = 1
            while (max(rawW / sampleSize, rawH / sampleSize) > maxDim * 2) {
                sampleSize *= 2
            }

            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            decoded = resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            } ?: return null

            val orientation = try {
                resolver.openInputStream(uri)?.use { stream ->
                    ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )
                } ?: ExifInterface.ORIENTATION_NORMAL
            } catch (_: Throwable) {
                ExifInterface.ORIENTATION_NORMAL
            }

            oriented = applyExifTransform(decoded, orientation, maxDim)
            val target = oriented
            val w = target.width
            val h = target.height
            if (w <= 0 || h <= 0) return null

            val pixels = IntArray(w * h)
            target.getPixels(pixels, 0, w, 0, 0, w, h)
            RgbImageBuffer(w, h, pixels)
        } catch (_: Throwable) {
            null
        } finally {
            if (oriented != null && oriented !== decoded && !oriented.isRecycled) {
                oriented.recycle()
            }
            if (decoded != null && !decoded.isRecycled) {
                decoded.recycle()
            }
        }
    }

    private fun applyExifTransform(bitmap: Bitmap, orientation: Int, maxDim: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
        }

        val rotatedW = if (orientation == ExifInterface.ORIENTATION_ROTATE_90 ||
            orientation == ExifInterface.ORIENTATION_ROTATE_270 ||
            orientation == ExifInterface.ORIENTATION_TRANSPOSE ||
            orientation == ExifInterface.ORIENTATION_TRANSVERSE
        ) bitmap.height else bitmap.width

        val rotatedH = if (rotatedW == bitmap.height) bitmap.width else bitmap.height
        val maxSide = max(rotatedW, rotatedH)
        if (maxSide > maxDim) {
            val scale = maxDim.toFloat() / maxSide
            matrix.postScale(scale, scale)
        }

        return if (matrix.isIdentity) {
            bitmap
        } else {
            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        }
    }
}
