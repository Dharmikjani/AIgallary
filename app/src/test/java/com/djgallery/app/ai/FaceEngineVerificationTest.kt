package com.djgallery.app.ai

import ai.onnxruntime.OrtEnvironment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class FaceEngineVerificationTest {

    private fun resolveAssetModel(relativePath: String): File {
        val candidates = listOf(
            File("src/main/assets/$relativePath"),
            File("app/src/main/assets/$relativePath")
        )
        return candidates.firstOrNull { it.exists() }
            ?: error("Could not locate asset $relativePath from ${File(".").absolutePath}")
    }

    @Test
    fun `scrfd 10g and adaface ir101 load via disk path and execute cleanly on jvm`() {
        val env = OrtEnvironment.getEnvironment()
        val detFile = resolveAssetModel("models/det_10g.onnx")
        val embFile = resolveAssetModel("models/adaface_ir_101.onnx")

        ScrfdDetector(env, detFile.absolutePath).use { detector ->
            val blank = RgbImageBuffer(640, 480, IntArray(640 * 480) { 0xFF808080.toInt() })
            val faces = detector.detect(blank)
            assertTrue("Blank synthetic image should detect 0 faces", faces.isEmpty())
        }

        EdgeFaceEmbedder(
            env = env,
            modelPath = embFile.absolutePath,
            useBgr = FaceEngine.EMBEDDER_USE_BGR,
            enableFlipTta = FaceEngine.ENABLE_FLIP_TTA
        ).use { embedder ->
            val syntheticCrop = RgbImageBuffer(112, 112, IntArray(112 * 112) { idx ->
                val x = idx % 112
                val y = idx / 112
                val r = (x * 2).coerceIn(0, 255)
                val g = (y * 2).coerceIn(0, 255)
                val b = (x + y).coerceIn(0, 255)
                (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            })
            val vec1 = embedder.embed(syntheticCrop)
            val vec2 = embedder.embed(syntheticCrop)
            assertEquals(512, vec1.size)

            var normSq = 0.0
            for (v in vec1) normSq += v * v
            assertEquals(1.0, sqrt(normSq), 1e-3)
            assertEquals(1.0f, EdgeFaceEmbedder.cosineSimilarity(vec1, vec2), 1e-4f)
        }
    }

    private fun loadPpmResource(name: String): RgbImageBuffer {
        val bytes = javaClass.classLoader?.getResourceAsStream(name)?.readBytes()
            ?: error("Missing $name test resource")
        var idx = 0
        fun nextToken(): String {
            while (idx < bytes.size && bytes[idx].toInt().toChar().isWhitespace()) idx++
            if (idx < bytes.size && bytes[idx] == '#'.code.toByte()) {
                while (idx < bytes.size && bytes[idx] != '\n'.code.toByte()) idx++
                return nextToken()
            }
            val start = idx
            while (idx < bytes.size && !bytes[idx].toInt().toChar().isWhitespace()) idx++
            return String(bytes, start, idx - start, Charsets.US_ASCII)
        }
        val magic = nextToken()
        require(magic == "P6") { "Expected P6 PPM, got $magic" }
        val w = nextToken().toInt()
        val h = nextToken().toInt()
        nextToken() // maxval 255
        idx++ // single whitespace byte after maxval
        val argb = IntArray(w * h)
        for (p in 0 until (w * h)) {
            val r = bytes[idx++].toInt() and 0xFF
            val g = bytes[idx++].toInt() and 0xFF
            val b = bytes[idx++].toInt() and 0xFF
            argb[p] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return RgbImageBuffer(w, h, argb)
    }

    @Test
    fun `end to end detection alignment and embedding separates distinct people on real group photo`() {
        val image = loadPpmResource("t1.ppm")
        val w = image.width
        val h = image.height
        val argb = image.argbPixels

        val env = OrtEnvironment.getEnvironment()
        val detFile = resolveAssetModel("models/det_10g.onnx")
        val embFile = resolveAssetModel("models/adaface_ir_101.onnx")

        val tDet0 = System.currentTimeMillis()
        val detections = ScrfdDetector(env, detFile.absolutePath).use { detector ->
            detector.detect(image, scoreThreshold = 0.45f, nmsThreshold = 0.40f)
        }
        println("SCRFD-10G detected ${detections.size} faces in t1.jpg (${w}x${h}) in ${System.currentTimeMillis() - tDet0}ms")
        assertTrue("Expected at least 5 faces in t1.jpg, got ${detections.size}", detections.size >= 5)

        val darkened = RgbImageBuffer(w, h, IntArray(argb.size) { idx ->
            val p = argb[idx]
            val r = (((p ushr 16) and 0xFF) * 0.78f).toInt()
            val g = (((p ushr 8) and 0xFF) * 0.78f).toInt()
            val b = ((p and 0xFF) * 0.78f).toInt()
            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        })
        val darkDet = ScrfdDetector(env, detFile.absolutePath).use { it.detect(darkened) }
        assertTrue(darkDet.isNotEmpty())
        val origBest = detections.maxBy { (it.right - it.left) * (it.bottom - it.top) }
        val origBestIdx = detections.indexOf(origBest)
        val darkBest = darkDet.maxBy { (it.right - it.left) * (it.bottom - it.top) }
        val alignedFaces = detections.map { det ->
            val aligned = FaceAligner.alignFace(image, det.keypoints)
            val q = FaceAligner.computeQualityScore(
                alignedFace = aligned,
                faceWidthPx = det.right - det.left,
                faceHeightPx = det.bottom - det.top,
                detScore = det.score,
                keypointsPx = det.keypoints
            )
            assertTrue("Quality score should be positive", q > 0.1f)
            aligned
        }
        val darkAligned = FaceAligner.alignFace(darkened, darkBest.keypoints)
        val origBestFlipped = RgbImageBuffer(112, 112, IntArray(112 * 112) { idx ->
            val x = idx % 112
            val y = idx / 112
            alignedFaces[origBestIdx].argbPixels[y * 112 + (111 - x)]
        })

        fun evaluateConfig(useBgr: Boolean, enableFlipTta: Boolean): Triple<Float, Float, Float> {
            val tEmb0 = System.currentTimeMillis()
            val (embeddings, darkSim, flipSim) = EdgeFaceEmbedder(
                env = env,
                modelPath = embFile.absolutePath,
                useBgr = useBgr,
                enableFlipTta = enableFlipTta
            ).use { embedder ->
                val embs = alignedFaces.map { embedder.embed(it) }
                val darkVec = embedder.embed(darkAligned)
                val flipVec = embedder.embed(origBestFlipped)
                Triple(
                    embs,
                    EdgeFaceEmbedder.cosineSimilarity(embs[origBestIdx], darkVec),
                    EdgeFaceEmbedder.cosineSimilarity(embs[origBestIdx], flipVec)
                )
            }
            val embMs = System.currentTimeMillis() - tEmb0
            var maxPairSim = -1f
            var sumPairSim = 0f
            var pairCount = 0
            for (i in embeddings.indices) {
                for (j in (i + 1) until embeddings.size) {
                    val sim = EdgeFaceEmbedder.cosineSimilarity(embeddings[i], embeddings[j])
                    if (sim > maxPairSim) maxPairSim = sim
                    sumPairSim += sim
                    pairCount++
                }
            }
            val avgPairSim = if (pairCount > 0) sumPairSim / pairCount else 0f
            val margin = darkSim - maxPairSim
            println(
                "AdaFace IR-101 [useBgr=$useBgr flipTta=$enableFlipTta]: " +
                    "maxPair=$maxPairSim avgPair=$avgPairSim darkSelf=$darkSim flipSelf=$flipSim " +
                    "margin=$margin embMs=${embMs}ms"
            )
            return Triple(maxPairSim, darkSim, margin)
        }

        // Empirically compare RGB vs BGR and Flip TTA on real photo t1.jpg
        evaluateConfig(useBgr = false, enableFlipTta = false)
        evaluateConfig(useBgr = true, enableFlipTta = false)
        evaluateConfig(useBgr = false, enableFlipTta = true)
        val (activeMaxPair, activeDarkSelf, _) = evaluateConfig(
            useBgr = FaceEngine.EMBEDDER_USE_BGR,
            enableFlipTta = FaceEngine.ENABLE_FLIP_TTA
        )

        assertTrue(
            "Expected distinct people max similarity < 0.35, got $activeMaxPair",
            activeMaxPair < 0.35f
        )
        assertTrue(
            "Expected darkened same face similarity > 0.85, got $activeDarkSelf",
            activeDarkSelf > 0.85f
        )
    }

    @Test
    fun `face aligner preserves 5-point similarity geometry under rotation and scale`() {
        val w = 300
        val h = 300
        val pixels = IntArray(w * h) { 0xFF101010.toInt() }

        val angle = 0.35
        val scale = 1.6
        val tx = 80.0
        val ty = 55.0
        val dstX = floatArrayOf(38.2946f, 73.5318f, 56.0252f, 41.5493f, 70.7299f)
        val dstY = floatArrayOf(51.6963f, 51.5014f, 71.7366f, 92.3655f, 92.2041f)

        val srcPoints = (0 until 5).map { i ->
            val sx = (scale * (cos(angle) * dstX[i] - sin(angle) * dstY[i]) + tx).toFloat()
            val sy = (scale * (sin(angle) * dstX[i] + cos(angle) * dstY[i]) + ty).toFloat()
            val ix = sx.toInt()
            val iy = sy.toInt()
            for (dy in -1..1) {
                for (dx in -1..1) {
                    val px = (ix + dx).coerceIn(0, w - 1)
                    val py = (iy + dy).coerceIn(0, h - 1)
                    pixels[py * w + px] = 0xFFFFFFFF.toInt()
                }
            }
            FacePoint(sx, sy)
        }

        val aligned = FaceAligner.alignFace(RgbImageBuffer(w, h, pixels), srcPoints)
        assertEquals(112, aligned.width)
        assertEquals(112, aligned.height)

        for (i in 0 until 5) {
            val dx = dstX[i].toInt()
            val dy = dstY[i].toInt()
            val argb = aligned.argbPixels[dy * 112 + dx]
            val r = (argb ushr 16) and 0xFF
            assertTrue("Expected aligned landmark $i to map brightly, got r=$r", r > 180)
        }
    }

    @Test
    fun `multi anchor clustering respects negative constraints and quality diversity`() {
        val anchorA1 = unitBasis(512, 0)
        val anchorA2 = unitMix(512, 0, 1, 0.7f)
        val anchorB = unitBasis(512, 2)

        val personA = MultiAnchorClusteringCore.ClusterPerson(
            personId = 1L,
            isNamed = true,
            anchors = listOf(
                MultiAnchorClusteringCore.ClusterAnchor(anchorA1, isLocked = true, qualityScore = 0.9f),
                MultiAnchorClusteringCore.ClusterAnchor(anchorA2, isLocked = false, qualityScore = 0.85f)
            )
        )
        val personB = MultiAnchorClusteringCore.ClusterPerson(
            personId = 2L,
            isNamed = false,
            anchors = listOf(
                MultiAnchorClusteringCore.ClusterAnchor(anchorB, isLocked = false, qualityScore = 0.8f)
            )
        )

        val probeCloseToA = unitMix(512, 0, 1, 0.9f)
        assertEquals(
            1L,
            MultiAnchorClusteringCore.findBestMatchingPerson(
                embedding = probeCloseToA,
                persons = listOf(personA, personB),
                blockedPersonIds = emptySet(),
                threshold = 0.46f
            )
        )

        assertNull(
            MultiAnchorClusteringCore.findBestMatchingPerson(
                embedding = probeCloseToA,
                persons = listOf(personA, personB),
                blockedPersonIds = setOf(1L),
                threshold = 0.46f
            )
        )

        // Diverse anchor selection prioritizes locked anchors & drops low-quality/near-dup noise
        val f1 = MultiAnchorClusteringCore.ClusterFace(1, anchorA1, 0.9f, 1L, false, false)
        val f2 = MultiAnchorClusteringCore.ClusterFace(2, anchorA1.copyOf(), 0.85f, 1L, false, false)
        val f3 = MultiAnchorClusteringCore.ClusterFace(3, unitBasis(512, 3), 0.7f, 1L, true, false)
        val f4 = MultiAnchorClusteringCore.ClusterFace(4, unitBasis(512, 4), 0.1f, 1L, false, false)

        val selected = MultiAnchorClusteringCore.selectDiverseAnchors(listOf(f1, f2, f3, f4))
        assertTrue(selected.any { it.isLocked && abs(EdgeFaceEmbedder.cosineSimilarity(it.embedding, f3.embedding) - 1f) < 1e-4f })
        assertTrue(selected.none { abs(EdgeFaceEmbedder.cosineSimilarity(it.embedding, f4.embedding) - 1f) < 1e-4f })

        // Verify findSimilarFaces flags close auto neighbors and ignores user-locked faces
        val rejectedEmb = unitBasis(512, 10)
        val similarAuto = MultiAnchorClusteringCore.ClusterFace(10, unitMix(512, 10, 11, 0.8f), 0.7f, 1L, false, false)
        val similarLocked = MultiAnchorClusteringCore.ClusterFace(11, unitMix(512, 10, 12, 0.95f), 0.9f, 1L, true, false)
        val unrelated = MultiAnchorClusteringCore.ClusterFace(12, unitBasis(512, 13), 0.8f, 1L, false, false)
        val suggestions = MultiAnchorClusteringCore.findSimilarFaces(
            rejectedEmbeddings = listOf(rejectedEmb),
            remainingFaces = listOf(similarAuto, similarLocked, unrelated)
        )
        assertEquals(1, suggestions.size)
        assertEquals(10L, suggestions.first().first.faceId)
    }

    @Test
    fun `top 3 consensus resists single noisy anchor while locked anchor stays authoritative`() {
        val noisyAnchor = unitBasis(512, 20)
        val cleanA1 = unitBasis(512, 21)
        val cleanA2 = unitBasis(512, 22)
        val probe = unitMix(512, 20, 23, 0.55f) // 0.55 sim to noisyAnchor, 0.0 to cleanA1/cleanA2

        val clusterWithUnlockedNoise = MultiAnchorClusteringCore.ClusterPerson(
            personId = 1L,
            isNamed = false,
            anchors = listOf(
                MultiAnchorClusteringCore.ClusterAnchor(noisyAnchor, isLocked = false, qualityScore = 0.5f),
                MultiAnchorClusteringCore.ClusterAnchor(cleanA1, isLocked = false, qualityScore = 0.9f),
                MultiAnchorClusteringCore.ClusterAnchor(cleanA2, isLocked = false, qualityScore = 0.9f)
            )
        )
        // 0.70 * 0.55 = 0.385 < 0.46 -> rejected!
        assertNull(
            MultiAnchorClusteringCore.findBestMatchingPerson(
                embedding = probe,
                persons = listOf(clusterWithUnlockedNoise),
                blockedPersonIds = emptySet(),
                threshold = 0.46f
            )
        )

        val clusterWithLockedAnchor = clusterWithUnlockedNoise.copy(
            anchors = listOf(
                MultiAnchorClusteringCore.ClusterAnchor(noisyAnchor, isLocked = true, qualityScore = 0.9f),
                MultiAnchorClusteringCore.ClusterAnchor(cleanA1, isLocked = false, qualityScore = 0.9f),
                MultiAnchorClusteringCore.ClusterAnchor(cleanA2, isLocked = false, qualityScore = 0.9f)
            )
        )
        // Locked anchor match 0.55 >= 0.46 -> accepted!
        assertEquals(
            1L,
            MultiAnchorClusteringCore.findBestMatchingPerson(
                embedding = probe,
                persons = listOf(clusterWithLockedAnchor),
                blockedPersonIds = emptySet(),
                threshold = 0.46f
            )
        )
    }

    @Test
    fun `fast w600k_mbf recognizer loads via disk path and video helpers deduplicate highest quality`() {
        val env = OrtEnvironment.getEnvironment()
        val fastEmbFile = resolveAssetModel("models/w600k_mbf.onnx")
        EdgeFaceEmbedder(
            env = env,
            modelPath = fastEmbFile.absolutePath,
            useBgr = false,
            enableFlipTta = true
        ).use { embedder ->
            val syntheticCrop = RgbImageBuffer(112, 112, IntArray(112 * 112) { idx ->
                val x = idx % 112
                val y = idx / 112
                (0xFF shl 24) or ((x * 2).coerceIn(0, 255) shl 16) or ((y * 2).coerceIn(0, 255) shl 8) or ((x + y).coerceIn(0, 255))
            })
            val vec = embedder.embed(syntheticCrop)
            assertEquals(512, vec.size)
            var normSq = 0.0
            for (v in vec) normSq += v * v
            assertEquals(1.0, sqrt(normSq), 1e-3)
        }

        val ts = FaceEngine.computeVideoKeyframeTimestamps(10_000L, maxFrames = 6)
        assertEquals(6, ts.size)
        assertTrue(ts.first() in 700L..900L)
        assertTrue(ts.last() in 9100L..9300L)
        assertEquals(4, FaceEngine.computeVideoKeyframeTimestamps(8_000L, maxFrames = 6).size)
        assertEquals(3, FaceEngine.computeVideoKeyframeTimestamps(3_000L, maxFrames = 6).size)
        assertEquals(listOf(0L), FaceEngine.computeVideoKeyframeTimestamps(0L))
        assertEquals(0f, FaceEngine.computeFrameDiff(FloatArray(16) { 10f }, FloatArray(16) { 10f }), 1e-4f)
        assertTrue(FaceEngine.computeFrameDiff(FloatArray(16) { 10f }, FloatArray(16) { 30f }) > FaceEngine.VIDEO_STATIC_DIFF_THRESHOLD)

        // Verify IoU box matching used for v3 -> v2 label/rejection transfer
        assertEquals(1.0f, FaceEngine.boxIou(0.1f, 0.1f, 0.5f, 0.5f, 0.1f, 0.1f, 0.5f, 0.5f), 1e-4f)
        assertTrue(FaceEngine.boxIou(0.1f, 0.1f, 0.5f, 0.5f, 0.12f, 0.12f, 0.52f, 0.52f) >= FaceEngine.TRANSFER_IOU_THRESHOLD)
        assertEquals(0.0f, FaceEngine.boxIou(0.0f, 0.0f, 0.2f, 0.2f, 0.5f, 0.5f, 0.7f, 0.7f), 1e-4f)

        val baseFace = com.djgallery.app.data.local.FaceEntity(
            mediaStoreId = 1L,
            leftNorm = 0.1f, topNorm = 0.1f, rightNorm = 0.3f, bottomNorm = 0.3f,
            leftEyeX = 0.15f, leftEyeY = 0.15f, rightEyeX = 0.25f, rightEyeY = 0.15f,
            noseX = 0.2f, noseY = 0.2f, mouthLeftX = 0.16f, mouthLeftY = 0.25f,
            mouthRightX = 0.24f, mouthRightY = 0.25f,
            detScore = 0.9f, qualityScore = 0.5f, embedding = null,
            modelVersion = 3, videoTimestampMs = 1000L
        )
        val vecA1 = unitBasis(512, 0)
        val vecA2 = unitMix(512, 0, 1, 0.95f) // same person (> 0.62)
        val vecB = unitBasis(512, 2)           // different person

        val deduped = FaceEngine.deduplicateVideoFaces(
            listOf(
                baseFace.copy(faceId = 1, qualityScore = 0.45f, videoTimestampMs = 1000L) to vecA1,
                baseFace.copy(faceId = 2, qualityScore = 0.88f, videoTimestampMs = 3000L) to vecA2,
                baseFace.copy(faceId = 3, qualityScore = 0.72f, videoTimestampMs = 5000L) to vecB
            )
        )
        assertEquals(2, deduped.size)
        assertTrue(deduped.any { it.faceId == 2L && it.videoTimestampMs == 3000L })
        assertTrue(deduped.any { it.faceId == 3L && it.videoTimestampMs == 5000L })
    }

    @Test
    fun `sota clustering enforces smart same-photo constraint margin gate and snn chinese whispers`() {
        val embA = unitBasis(512, 0)
        val embSameLow = unitMix(512, 0, 1, 0.55f)     // sibling/ambiguous in same photo (< 0.72)
        val embSameCollage = unitMix(512, 0, 1, 0.85f) // collage/mirror in same photo (>= 0.72)

        val personA = MultiAnchorClusteringCore.buildClusterPerson(
            personId = 1L,
            isNamed = false,
            faces = listOf(
                MultiAnchorClusteringCore.ClusterFace(
                    faceId = 1L, embedding = embA, qualityScore = 0.9f, personId = 1L,
                    isLockedAssignment = false, isIgnored = false, mediaStoreId = 100L, isVideo = false
                )
            )
        )
        // Sibling/friend in same still photo (sim 0.55 < 0.72) must be BLOCKED
        assertNull(
            MultiAnchorClusteringCore.findBestMatchingPerson(
                embedding = embSameLow,
                persons = listOf(personA),
                blockedPersonIds = emptySet(),
                threshold = 0.45f,
                candMediaStoreId = 100L,
                candIsVideo = false,
                samePhotoAllowSim = 0.72f
            )
        )
        // Collage/mirror of same person in same photo (sim 0.85 >= 0.72) must be ALLOWED
        assertEquals(
            1L,
            MultiAnchorClusteringCore.findBestMatchingPerson(
                embedding = embSameCollage,
                persons = listOf(personA),
                blockedPersonIds = emptySet(),
                threshold = 0.45f,
                candMediaStoreId = 100L,
                candIsVideo = false,
                samePhotoAllowSim = 0.72f
            )
        )

        // Margin gate: true borderline tie (sim ~0.50 vs ~0.48, gap 0.02 < 0.04) stays unassigned
        val personB = MultiAnchorClusteringCore.buildClusterPerson(
            personId = 2L,
            isNamed = false,
            faces = listOf(
                MultiAnchorClusteringCore.ClusterFace(
                    faceId = 2L, embedding = unitBasis(512, 1), qualityScore = 0.9f, personId = 2L,
                    isLockedAssignment = false, isIgnored = false, mediaStoreId = 200L, isVideo = false
                )
            )
        )
        val tieProbe = FloatArray(512).apply {
            this[0] = 0.50f
            this[1] = 0.48f
            this[2] = sqrt(1f - 0.50f * 0.50f - 0.48f * 0.48f)
        }
        assertNull(
            MultiAnchorClusteringCore.findBestMatchingPerson(
                embedding = tieProbe,
                persons = listOf(personA, personB),
                blockedPersonIds = emptySet(),
                threshold = 0.45f,
                marginMin = 0.04f
            )
        )

        // SNN + Chinese Whispers groups two faces of same identity and separates unrelated face
        val cwFaces = listOf(
            MultiAnchorClusteringCore.ClusterFace(10L, unitBasis(512, 5), 0.9f, null, false, false, 1L),
            MultiAnchorClusteringCore.ClusterFace(11L, unitMix(512, 5, 6, 0.92f), 0.85f, null, false, false, 2L),
            MultiAnchorClusteringCore.ClusterFace(12L, unitBasis(512, 7), 0.88f, null, false, false, 3L)
        )
        val outLabels = MultiAnchorClusteringCore.runSnnChineseWhispers(
            faces = cwFaces,
            seedLabels = longArrayOf(-1L, -2L, -3L),
            pinnedMask = booleanArrayOf(false, false, false),
            blockedByFace = emptyMap(),
            snnMinSim = 0.38f,
            mergeEdgeThresh = 0.45f,
            samePhotoAllowSim = 0.72f,
            eventBurstBonus = 0.03f
        )
        assertEquals(outLabels[0], outLabels[1])
        assertTrue(outLabels[2] != outLabels[0])
    }

    private fun unitBasis(dim: Int, index: Int): FloatArray = FloatArray(dim).apply { this[index] = 1f }

    private fun unitMix(dim: Int, i1: Int, i2: Int, w1: Float): FloatArray {
        val v = FloatArray(dim)
        v[i1] = w1
        v[i2] = sqrt(1f - w1 * w1)
        return v
    }
}
