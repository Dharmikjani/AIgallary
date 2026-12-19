package com.djgallery.app.ai

import kotlin.math.abs
import kotlin.math.roundToInt

data class HashedPhoto(
    val mediaStoreId: Long,
    val dHash: Long,
    val sharpness: Float,
    val dateTakenMs: Long
)

data class DuplicateGroup(
    val groupId: Int,
    val items: List<HashedPhoto>,
    val recommendedKeepId: Long
)

/**
 * Pure Kotlin perceptual difference hash (dHash 64-bit) + Laplacian sharpness scoring
 * for offline burst shot & near-duplicate cleanup.
 */
object PerceptualHash {

    fun computeDHash(image: RgbImageBuffer): Long {
        val targetW = 9
        val targetH = 8
        val gray = FloatArray(targetW * targetH)
        val cellW = image.width.toFloat() / targetW
        val cellH = image.height.toFloat() / targetH

        for (y in 0 until targetH) {
            val y0 = (y * cellH).toInt().coerceIn(0, image.height - 1)
            val y1 = ((y + 1) * cellH).toInt().coerceIn(y0 + 1, image.height)
            for (x in 0 until targetW) {
                val x0 = (x * cellW).toInt().coerceIn(0, image.width - 1)
                val x1 = ((x + 1) * cellW).toInt().coerceIn(x0 + 1, image.width)
                var sum = 0f
                var count = 0
                for (sy in y0 until y1) {
                    val row = sy * image.width
                    for (sx in x0 until x1) {
                        val p = image.argbPixels[row + sx]
                        val r = (p ushr 16) and 0xFF
                        val g = (p ushr 8) and 0xFF
                        val b = p and 0xFF
                        sum += 0.299f * r + 0.587f * g + 0.114f * b
                        count++
                    }
                }
                gray[y * targetW + x] = if (count > 0) sum / count else 0f
            }
        }

        var hash = 0L
        var bit = 0
        for (y in 0 until 8) {
            for (x in 0 until 8) {
                val left = gray[y * targetW + x]
                val right = gray[y * targetW + x + 1]
                if (left < right) {
                    hash = hash or (1L shl bit)
                }
                bit++
            }
        }
        return hash
    }

    fun computeSharpness(image: RgbImageBuffer): Float {
        val w = image.width
        val h = image.height
        if (w < 8 || h < 8) return 0f
        val step = maxOf(1, (minOf(w, h) / 128f).roundToInt())
        val lumaW = w / step
        val lumaH = h / step
        val luma = FloatArray(lumaW * lumaH)
        for (y in 0 until lumaH) {
            val srcRow = (y * step) * w
            for (x in 0 until lumaW) {
                val p = image.argbPixels[srcRow + x * step]
                val r = (p ushr 16) and 0xFF
                val g = (p ushr 8) and 0xFF
                val b = p and 0xFF
                luma[y * lumaW + x] = 0.299f * r + 0.587f * g + 0.114f * b
            }
        }

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for (y in 1 until lumaH - 1) {
            val row = y * lumaW
            for (x in 1 until lumaW - 1) {
                val idx = row + x
                val lap = 4f * luma[idx] - luma[idx - 1] - luma[idx + 1] - luma[idx - lumaW] - luma[idx + lumaW]
                sum += lap
                sumSq += lap * lap
                count++
            }
        }
        if (count == 0) return 0f
        val mean = sum / count
        return ((sumSq / count) - (mean * mean)).toFloat().coerceAtLeast(0f)
    }

    fun hammingDistance(a: Long, b: Long): Int = java.lang.Long.bitCount(a xor b)

    fun groupNearDuplicates(
        photos: List<HashedPhoto>,
        strictDistance: Int = 6,
        burstDistance: Int = 11,
        burstWindowMs: Long = 10 * 60 * 1000L
    ): List<DuplicateGroup> {
        val sorted = photos.sortedByDescending { it.dateTakenMs }
        val visited = BooleanArray(sorted.size)
        val groups = ArrayList<DuplicateGroup>()

        for (i in sorted.indices) {
            if (visited[i]) continue
            val seed = sorted[i]
            val bucket = mutableListOf(seed)
            visited[i] = true

            for (j in (i + 1) until sorted.size) {
                if (visited[j]) continue
                val other = sorted[j]
                val dist = hammingDistance(seed.dHash, other.dHash)
                val closeInTime = abs(seed.dateTakenMs - other.dateTakenMs) <= burstWindowMs
                if (dist <= strictDistance || (closeInTime && dist <= burstDistance)) {
                    bucket.add(other)
                    visited[j] = true
                }
            }

            if (bucket.size >= 2) {
                val best = bucket.maxBy { it.sharpness }
                groups.add(
                    DuplicateGroup(
                        groupId = groups.size + 1,
                        items = bucket,
                        recommendedKeepId = best.mediaStoreId
                    )
                )
            }
        }
        return groups
    }
}
