package com.djgallery.app.ai

import com.djgallery.app.data.local.EmbeddingCodec
import com.djgallery.app.data.local.FaceEntity
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.local.PersonEntity
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

class UniverseEngineTest {

    private fun randUnit(rng: Random, dim: Int = 512): FloatArray {
        val v = FloatArray(dim) { rng.nextDouble(-1.0, 1.0).toFloat() }
        return UniverseEngine.l2NormalizeInPlace(v)
    }

    private fun perturb(base: FloatArray, rng: Random, scale: Float): FloatArray {
        val v = FloatArray(base.size) { base[it] + (rng.nextDouble(-1.0, 1.0).toFloat() * scale) }
        return UniverseEngine.l2NormalizeInPlace(v)
    }

    private fun makeMedia(id: Long, dateMs: Long, isVideo: Boolean = false): MediaEntity = MediaEntity(
        mediaStoreId = id, contentUri = "content://media/$id", displayName = "img_$id.jpg",
        bucketId = 1L, bucketName = "Camera", relativePath = "DCIM/", mimeType = if (isVideo) "video/mp4" else "image/jpeg",
        isVideo = isVideo, durationMs = 0L, width = 1200, height = 900, sizeBytes = 1000L,
        dateTakenMs = dateMs, dateModifiedSec = dateMs / 1000L
    )

    private fun makeFace(fid: Long, mid: Long, pid: Long, vec: FloatArray, q: Float = 0.85f): FaceEntity = FaceEntity(
        faceId = fid, mediaStoreId = mid, leftNorm = 0.2f, topNorm = 0.2f, rightNorm = 0.6f, bottomNorm = 0.6f,
        leftEyeX = 0.3f, leftEyeY = 0.35f, rightEyeX = 0.5f, rightEyeY = 0.35f, noseX = 0.4f, noseY = 0.45f,
        mouthLeftX = 0.32f, mouthLeftY = 0.52f, mouthRightX = 0.48f, mouthRightY = 0.52f,
        detScore = 0.9f, qualityScore = q, embedding = EmbeddingCodec.encode(vec),
        personId = pid, modelVersion = 3
    )

    @Test
    fun `face universe, island, raw views, exact radar, and photo multi-face distances stay exact`() {
        val rng = Random(7)
        val baseA = randUnit(rng)
        val baseB = UniverseEngine.l2NormalizeInPlace(FloatArray(512) { baseA[it] * 0.78f + randUnit(rng)[it] * 0.625f })
        val baseC = randUnit(rng)

        val persons = listOf(
            PersonEntity(1L, name = "Mom", isPinned = true),
            PersonEntity(2L, name = "Lookalike"),
            PersonEntity(3L, name = "Friend")
        )
        val media = ArrayList<MediaEntity>()
        val faces = ArrayList<FaceEntity>()
        var mid = 1L
        var fid = 1L

        val dates = listOf(-9999999999L, 1577836800000L, 1640995200000L, 1704067200000L, 1735689600000L)
        for ((i, d) in dates.withIndex()) {
            media.add(makeMedia(mid, d, isVideo = (i == 4)))
            faces.add(makeFace(fid++, mid, 1L, perturb(baseA, rng, if (i == 0) 0.04f else 0.004f), q = if (i == 0) 0.45f else 0.9f))
            if (i in 1..3) {
                faces.add(makeFace(fid++, mid, 3L, perturb(baseC, rng, 0.004f)))
            }
            mid++
        }
        repeat(3) {
            media.add(makeMedia(mid, 1704067200000L))
            faces.add(makeFace(fid++, mid, 2L, perturb(baseB, rng, 0.004f)))
            mid++
        }

        val snap = UniverseEngine.buildSnapshot(faces, persons, media, modelVersion = 3)
        assertEquals(11, snap.faceCount)

        // 1. Face Universe Cosmos
        val cosmos = UniverseEngine.buildFaceUniverse(snap, minPhotos = 2, maxPeople = 20, layout = "umap")
        assertEquals(3, cosmos.nodes.size)
        assertEquals(2020, cosmos.yearMin)
        assertEquals(2025, cosmos.yearMax)
        val mom = cosmos.nodes.first { it.personId == 1L }
        assertEquals(1, mom.videoFaceCount)
        assertTrue(mom.coPeople.any { it.personId == 3L && it.count == 3 })

        // 2. Island View (core < outlier + foreign lookalike orbiters)
        val island = UniverseEngine.buildFaceIsland(snap, personId = 1L)
        assertNotNull(island)
        assertEquals(5, island!!.totalFaces)
        assertTrue(island.neighbors.any { it.personId == 2L && it.isForeign })

        // 3. Raw PCA & Raw 3 Axes (literal untouched DB coordinates!)
        val rawPca = UniverseEngine.buildRawFacesSpace(snap, mode = "raw_pca", maxFaces = 50)
        assertEquals(11, rawPca.faces.size)
        val tv = rawPca.topVarDims.take(3)
        val rawAxes = UniverseEngine.buildRawFacesSpace(snap, mode = "raw_axes", maxFaces = 50, dimX = tv[0], dimY = tv[1], dimZ = tv[2])
        val f0 = rawAxes.faces.first()
        val origVec = snap.entryByFaceId[f0.faceId]!!.vector
        assertEquals(origVec[tv[0]], f0.rawX, 1e-5f)
        assertEquals(origVec[tv[1]], f0.rawY, 1e-5f)
        assertEquals(origVec[tv[2]], f0.rawZ, 1e-5f)

        // 4. Exact Face Metric Radar (0% radial distortion!)
        val fRadar = UniverseEngine.buildFaceMetricRadar(snap, f0.faceId, limit = 10, includeFar = true)
        assertNotNull(fRadar)
        for (node in fRadar!!.faces) {
            val r = sqrt(node.pos.x * node.pos.x + node.pos.y * node.pos.y + node.pos.z * node.pos.z)
            assertTrue("Radius mismatch: r=$r vs d=${node.cosineDist}", abs(r - node.cosineDist) < 1e-3f)
        }

        // 5. Photo Cosmos & Photo Metric Radar (multi-face Chamfer!)
        val pCosmos = UniverseEngine.buildPhotoCosmos(snap, maxPhotos = 20, groupFilter = "all", layout = "umap")
        assertEquals(8, pCosmos.totalIndexedPhotos)
        val pRadar = UniverseEngine.buildPhotoMetricRadar(snap, targetMediaId = 2L, limit = 7)
        assertNotNull(pRadar)
        for (node in pRadar!!.nodes) {
            val r = sqrt(node.pos.x * node.pos.x + node.pos.y * node.pos.y + node.pos.z * node.pos.z)
            assertTrue("Photo radius mismatch: r=$r vs d=${node.cosineDist}", abs(r - node.cosineDist) < 1e-3f)
        }

        val cmp = UniverseEngine.compareTwoPhotos(snap, 2L, 3L)
        assertNotNull(cmp)
        assertEquals(2, cmp!!.sharedPeopleCount)
        assertEquals(1f - cmp.sim, cmp.cosineDist, 1e-4f)
    }
}
