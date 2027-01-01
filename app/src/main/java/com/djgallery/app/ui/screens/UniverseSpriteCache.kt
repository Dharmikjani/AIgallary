package com.djgallery.app.ui.screens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ColorSpace
import android.graphics.ImageDecoder as PlatformImageDecoder
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.util.LruCache
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import com.djgallery.app.ai.FaceCropRef
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Collections
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Memory-bounded LruCache (~6 MB max) loading circular 72x72 face sprites and rounded
 * aspect-preserving 112px photo thumbnails on Dispatchers.IO for 60-90Hz Compose Canvas rendering.
 */
class UniverseSpriteCache(
    private val context: Context,
    private val onSpriteReady: () -> Unit
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    @Volatile
    private var closed = false
    private val inFlightFaces = Collections.synchronizedSet(HashSet<Long>())
    private val inFlightPhotos = Collections.synchronizedSet(HashSet<Long>())
    private val failedFaces = Collections.synchronizedSet(HashSet<Long>())
    private val failedPhotos = Collections.synchronizedSet(HashSet<Long>())

    private val faceCache = object : LruCache<Long, ImageBitmap>(180) {
        override fun sizeOf(key: Long, value: ImageBitmap): Int = 1
    }

    private val photoCache = object : LruCache<Long, ImageBitmap>(120) {
        override fun sizeOf(key: Long, value: ImageBitmap): Int = 1
    }

    fun getFaceSprite(ref: FaceCropRef): ImageBitmap? {
        if (closed) return null
        faceCache.get(ref.faceId)?.let { return it }
        if (ref.faceId in failedFaces || !inFlightFaces.add(ref.faceId)) return null
        scope.launch {
            try {
                val src = decodeThumbBitmap(ref.contentUri, maxDim = 256, videoTimestampMs = ref.videoTimestampMs)
                if (src == null) {
                    failedFaces.add(ref.faceId)
                    return@launch
                }
                val cropped = bakeCircularFace(src, ref)
                if (cropped !== src && !src.isRecycled) src.recycle()
                if (closed) {
                    if (!cropped.isRecycled) cropped.recycle()
                    return@launch
                }
                faceCache.put(ref.faceId, cropped.asImageBitmap())
                withContext(Dispatchers.Main.immediate) {
                    if (!closed) onSpriteReady()
                }
            } catch (_: Throwable) {
                failedFaces.add(ref.faceId)
            } finally {
                inFlightFaces.remove(ref.faceId)
            }
        }
        return null
    }

    fun getPhotoSprite(mediaId: Long, contentUri: String, isVideo: Boolean): ImageBitmap? {
        if (closed) return null
        photoCache.get(mediaId)?.let { return it }
        if (mediaId in failedPhotos || !inFlightPhotos.add(mediaId)) return null
        scope.launch {
            try {
                val src = decodeThumbBitmap(contentUri, maxDim = 160, videoTimestampMs = if (isVideo) 500L else null)
                if (src == null) {
                    failedPhotos.add(mediaId)
                    return@launch
                }
                val rounded = bakeRoundedPhoto(src, maxSide = 128)
                if (rounded !== src && !src.isRecycled) src.recycle()
                if (closed) {
                    if (!rounded.isRecycled) rounded.recycle()
                    return@launch
                }
                photoCache.put(mediaId, rounded.asImageBitmap())
                withContext(Dispatchers.Main.immediate) {
                    if (!closed) onSpriteReady()
                }
            } catch (_: Throwable) {
                failedPhotos.add(mediaId)
            } finally {
                inFlightPhotos.remove(mediaId)
            }
        }
        return null
    }

    private fun decodeThumbBitmap(uriString: String, maxDim: Int, videoTimestampMs: Long?): Bitmap? {
        val uri = Uri.parse(uriString)
        if (videoTimestampMs != null) {
            val retriever = MediaMetadataRetriever()
            return try {
                retriever.setDataSource(context, uri)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                    retriever.getScaledFrameAtTime(
                        videoTimestampMs * 1000L,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC,
                        maxDim,
                        maxDim
                    )
                } else {
                    retriever.getFrameAtTime(videoTimestampMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                }
            } catch (_: Throwable) {
                null
            } finally {
                try { retriever.release() } catch (_: Throwable) {}
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            try {
                val source = PlatformImageDecoder.createSource(context.contentResolver, uri)
                return PlatformImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = PlatformImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                    val iw = info.size.width; val ih = info.size.height
                    val ms = max(iw, ih)
                    if (ms > maxDim && ms > 0) {
                        val s = maxDim.toFloat() / ms.toFloat()
                        decoder.setTargetSize(max(1, (iw * s).roundToInt()), max(1, (ih * s).roundToInt()))
                    }
                }
            } catch (_: Throwable) {
            }
        }
        return try {
            val resolver = context.contentResolver
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) } ?: return null
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
            var sample = 1
            while (max(bounds.outWidth / sample, bounds.outHeight / sample) > maxDim * 2) sample *= 2
            val opts = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
        } catch (_: Throwable) {
            null
        }
    }

    private fun bakeCircularFace(src: Bitmap, ref: FaceCropRef): Bitmap {
        val w = src.width; val h = src.height
        val boxW = max(1f, (ref.rightNorm - ref.leftNorm) * w)
        val boxH = max(1f, (ref.bottomNorm - ref.topNorm) * h)
        val cx = (ref.leftNorm + ref.rightNorm) * 0.5f * w
        val cy = (ref.topNorm + ref.bottomNorm) * 0.5f * h - boxH * 0.04f
        val half = max(boxW, boxH) * 0.92f
        val side = min(half * 2f, min(w, h).toFloat()).coerceAtLeast(1f)
        val l = (cx - side * 0.5f).coerceIn(0f, max(0f, w - side)).toInt()
        val t = (cy - side * 0.5f).coerceIn(0f, max(0f, h - side)).toInt()
        val r = (l + side.roundToInt()).coerceIn(l + 1, w)
        val b = (t + side.roundToInt()).coerceIn(t + 1, h)

        val size = 76
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val path = Path().apply { addCircle(size / 2f, size / 2f, size / 2f, Path.Direction.CW) }
        canvas.clipPath(path)
        canvas.drawBitmap(src, Rect(l, t, r, b), Rect(0, 0, size, size), Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
        return out
    }

    private fun bakeRoundedPhoto(src: Bitmap, maxSide: Int): Bitmap {
        val scale = min(1f, maxSide.toFloat() / max(src.width, src.height).coerceAtLeast(1))
        val dw = max(20, (src.width * scale).roundToInt())
        val dh = max(20, (src.height * scale).roundToInt())
        val out = Bitmap.createBitmap(dw, dh, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val rad = min(10f, min(dw, dh) * 0.14f)
        val path = Path().apply { addRoundRect(RectF(0f, 0f, dw.toFloat(), dh.toFloat()), rad, rad, Path.Direction.CW) }
        canvas.clipPath(path)
        canvas.drawBitmap(src, null, Rect(0, 0, dw, dh), Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
        return out
    }

    fun close() {
        closed = true
        scope.cancel()
        faceCache.evictAll()
        photoCache.evictAll()
    }
}
