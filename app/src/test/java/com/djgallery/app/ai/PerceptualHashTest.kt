package com.djgallery.app.ai

import ai.onnxruntime.OrtEnvironment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class PerceptualHashTest {

    @Test
    fun `dHash groups near identical images and recommends sharpest photo`() {
        val sharpPixels = IntArray(64 * 64) { idx ->
            val x = idx % 64
            val y = idx / 64
            val v = if (((x / 8) + (y / 8)) % 2 == 0) 240 else 15
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        val softerPixels = IntArray(64 * 64) { idx ->
            val x = idx % 64
            val y = idx / 64
            val v = if (((x / 8) + (y / 8)) % 2 == 0) 220 else 35
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        val differentPixels = IntArray(64 * 64) { idx ->
            val x = idx % 64
            val v = (x * 4).coerceIn(0, 255)
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }

        val sharpImg = RgbImageBuffer(64, 64, sharpPixels)
        val softerImg = RgbImageBuffer(64, 64, softerPixels)
        val diffImg = RgbImageBuffer(64, 64, differentPixels)

        val sharpSig = PerceptualHash.computeThumbSignature(sharpImg)
        val softSig = PerceptualHash.computeThumbSignature(softerImg)
        val diffSig = PerceptualHash.computeThumbSignature(diffImg)

        val hSharp = HashedPhoto(
            1L, PerceptualHash.computeDHash(sharpImg), PerceptualHash.computeSharpness(sharpImg), 1000L,
            64, 64, sharpSig?.first, sharpSig?.second
        )
        val hSoft = HashedPhoto(
            2L, PerceptualHash.computeDHash(softerImg), PerceptualHash.computeSharpness(softerImg), 2000L,
            64, 64, softSig?.first, softSig?.second
        )
        val hDiff = HashedPhoto(
            3L, PerceptualHash.computeDHash(diffImg), PerceptualHash.computeSharpness(diffImg), 3000L,
            64, 64, diffSig?.first, diffSig?.second
        )

        assertTrue(hSharp.sharpness > hSoft.sharpness)
        val groups = PerceptualHash.groupNearDuplicates(listOf(hSharp, hSoft, hDiff))
        assertEquals(1, groups.size)
        assertEquals(2, groups.first().items.size)
        assertEquals(1L, groups.first().recommendedKeepId)
    }

    @Test
    fun `balanced scrfd 2_5g model loads via disk path and detects faces on real group photo`() {
        val candidates = listOf(
            File("src/main/assets/models/scrfd_2.5g_bnkps.onnx"),
            File("app/src/main/assets/models/scrfd_2.5g_bnkps.onnx")
        )
        val file = candidates.firstOrNull { it.exists() } ?: error("scrfd_2.5g_bnkps.onnx missing")
        val bytes = javaClass.classLoader?.getResourceAsStream("t1.ppm")?.readBytes()
            ?: error("t1.ppm missing")
        var idx = 0
        fun nextToken(): String {
            while (idx < bytes.size && bytes[idx].toInt().toChar().isWhitespace()) idx++
            val start = idx
            while (idx < bytes.size && !bytes[idx].toInt().toChar().isWhitespace()) idx++
            return String(bytes, start, idx - start, Charsets.US_ASCII)
        }
        nextToken()
        val w = nextToken().toInt()
        val h = nextToken().toInt()
        nextToken()
        idx++
        val argb = IntArray(w * h)
        for (p in 0 until w * h) {
            val r = bytes[idx++].toInt() and 0xFF
            val g = bytes[idx++].toInt() and 0xFF
            val b = bytes[idx++].toInt() and 0xFF
            argb[p] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }

        val env = OrtEnvironment.getEnvironment()
        val faces = ScrfdDetector(env, file.absolutePath).use { det ->
            det.detect(RgbImageBuffer(w, h, argb), scoreThreshold = 0.45f)
        }
        assertTrue("Expected SCRFD-2.5G to detect >= 5 faces in t1.jpg, got ${faces.size}", faces.size >= 5)
    }
}
