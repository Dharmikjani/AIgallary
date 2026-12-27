package com.djgallery.app.ai

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class HashedPhoto(
    val mediaStoreId: Long,
    val dHash: Long,
    val sharpness: Float,
    val dateTakenMs: Long,
    val width: Int = 0,
    val height: Int = 0,
    val thumbRgb: FloatArray? = null,
    val thumbUnit: FloatArray? = null
)

data class DuplicateGroup(
    val groupId: Int,
    val items: List<HashedPhoto>,
    val recommendedKeepId: Long
)

/**
 * Pure Kotlin 2-step visual near-duplicate detector (matches web/cleanup.py):
 *   1. Excludes all-zero / all-one flat hashes.
 *   2. Enforces aspect-ratio match (+/-6%) so portrait & landscape never mix.
 *   3. Verifies candidate pairs directly on 16x16 RGB thumbnails (NCC + MAE) — zero reliance on file dates!
 *   4. Uses sharpest-anchor complete-link clustering (no Union-Find snowball chaining).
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

    /** Compute compact 16x16 RGB vector + zero-mean unit vector for date-independent duplicate verification. */
    fun computeThumbSignature(image: RgbImageBuffer): Pair<FloatArray, FloatArray>? {
        val side = 16
        val rgb = FloatArray(side * side * 3)
        val cellW = image.width.toFloat() / side
        val cellH = image.height.toFloat() / side
        var sumAll = 0.0
        var out = 0
        for (y in 0 until side) {
            val y0 = (y * cellH).toInt().coerceIn(0, image.height - 1)
            val y1 = ((y + 1) * cellH).toInt().coerceIn(y0 + 1, image.height)
            for (x in 0 until side) {
                val x0 = (x * cellW).toInt().coerceIn(0, image.width - 1)
                val x1 = ((x + 1) * cellW).toInt().coerceIn(x0 + 1, image.width)
                var sr = 0f
                var sg = 0f
                var sb = 0f
                var cnt = 0
                for (sy in y0 until y1) {
                    val row = sy * image.width
                    for (sx in x0 until x1) {
                        val p = image.argbPixels[row + sx]
                        sr += (p ushr 16) and 0xFF
                        sg += (p ushr 8) and 0xFF
                        sb += p and 0xFF
                        cnt++
                    }
                }
                val inv = if (cnt > 0) 1f / cnt else 0f
                val r = sr * inv
                val g = sg * inv
                val b = sb * inv
                rgb[out] = r
                rgb[out + 1] = g
                rgb[out + 2] = b
                sumAll += (r + g + b)
                out += 3
            }
        }
        val mean = (sumAll / rgb.size).toFloat()
        val unit = FloatArray(rgb.size)
        var normSq = 0.0
        for (i in rgb.indices) {
            val zm = rgb[i] - mean
            unit[i] = zm
            normSq += zm * zm
        }
        val norm = sqrt(normSq).toFloat()
        if (norm < 1e-3f) return null
        for (i in unit.indices) unit[i] /= norm
        return rgb to unit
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

    private fun aspectRatioClose(a: HashedPhoto, b: HashedPhoto, maxRelDiff: Float = 0.06f): Boolean {
        if (a.width <= 0 || a.height <= 0 || b.width <= 0 || b.height <= 0) return true
        val ra = a.width.toFloat() / a.height.toFloat()
        val rb = b.width.toFloat() / b.height.toFloat()
        return abs(ra - rb) / max(ra, rb) <= maxRelDiff
    }

    private fun isLowEntropy(dHash: Long): Boolean {
        val pop = java.lang.Long.bitCount(dHash)
        return pop < 6 || pop > 58
    }

    private fun visuallyVerified(dist: Int, a: HashedPhoto, b: HashedPhoto): Boolean {
        val lowEnt = isLowEntropy(a.dHash) || isLowEntropy(b.dHash)
        val rgbA = a.thumbRgb
        val unitA = a.thumbUnit
        val rgbB = b.thumbRgb
        val unitB = b.thumbUnit
        if (rgbA == null || unitA == null || rgbB == null || unitB == null) {
            return !lowEnt && dist <= 2
        }
        var dot = 0f
        var absDiffSum = 0f
        for (i in rgbA.indices) {
            dot += unitA[i] * unitB[i]
            absDiffSum += abs(rgbA[i] - rgbB[i])
        }
        val mae = absDiffSum / rgbA.size
        return when {
            lowEnt -> dot >= 0.94f && mae <= 20f
            dist <= 4 -> dot >= 0.90f && mae <= 30f
            dist <= 6 -> dot >= 0.94f && mae <= 22f
            else -> dot >= 0.95f && mae <= 18f
        }
    }

    fun groupNearDuplicates(
        photos: List<HashedPhoto>,
        maxDistance: Int = 6
    ): List<DuplicateGroup> {
        // Filter out pure flat all-zero / all-one hashes and sort sharpest first (best becomes anchor)
        val valid = photos
            .filter { it.dHash != 0L && it.dHash != -1L }
            .sortedByDescending { it.sharpness }
        val assigned = BooleanArray(valid.size)
        val groups = ArrayList<DuplicateGroup>()

        for (i in valid.indices) {
            if (assigned[i]) continue
            val seed = valid[i]
            val bucket = mutableListOf(seed)

            for (j in (i + 1) until valid.size) {
                if (assigned[j]) continue
                val other = valid[j]
                val dist = hammingDistance(seed.dHash, other.dHash)
                if (dist > maxDistance) continue
                if (!aspectRatioClose(seed, other)) continue
                if (!visuallyVerified(dist, seed, other)) continue
                bucket.add(other)
                assigned[j] = true
            }

            if (bucket.size >= 2) {
                assigned[i] = true
                groups.add(
                    DuplicateGroup(
                        groupId = groups.size + 1,
                        items = bucket,
                        recommendedKeepId = seed.mediaStoreId
                    )
                )
            }
        }
        return groups.sortedByDescending { it.items.size }
    }
}
