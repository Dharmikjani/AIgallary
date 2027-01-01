package com.djgallery.app.ai

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.SystemClock
import android.util.Log
import com.djgallery.app.data.local.EmbeddingCodec
import com.djgallery.app.data.local.FaceDao
import com.djgallery.app.data.local.FaceEntity
import com.djgallery.app.data.local.MediaDao
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.local.NegativeConstraintEntity
import com.djgallery.app.data.local.PersonDao
import com.djgallery.app.data.local.PersonEntity
import com.djgallery.app.data.media.MediaRepository
import com.djgallery.app.data.prefs.RecognizerProfile
import com.djgallery.app.data.prefs.ScanSpeedMode
import com.djgallery.app.data.prefs.StrictnessLevel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.roundToLong

class FaceEngine(
    private val context: Context,
    private val mediaDao: MediaDao,
    private val faceDao: FaceDao,
    private val personDao: PersonDao,
    val clusteringManager: FaceClusteringManager,
    private val withDbTransaction: suspend (suspend () -> Unit) -> Unit = { block -> block() }
) {
    private val loadMutex = Mutex()
    private val ortEnv: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private var reusableTilePixels: IntArray = IntArray(0)

    @Volatile
    private var detector: ScrfdDetector? = null

    @Volatile
    private var loadedDetectorAsset: String? = null

    @Volatile
    private var embedder: EdgeFaceEmbedder? = null

    @Volatile
    private var loadedEmbedderKey: String? = null

    suspend fun warmupModels(
        speedMode: ScanSpeedMode = ScanSpeedMode.EXTREME,
        recognizerProfile: RecognizerProfile = RecognizerProfile.EXTREME_ADAFACE,
        enableFlipTta: Boolean = true
    ) = withContext(Dispatchers.Default) {
        ensureModelsLoaded(speedMode, recognizerProfile, enableFlipTta)
    }

    private fun ensureAssetCopiedToDisk(assetPath: String): File {
        val outFile = File(context.filesDir, assetPath)
        val expectedLength = try {
            context.assets.openFd(assetPath).use { it.length }
        } catch (_: Exception) {
            -1L
        }
        if (outFile.exists() && outFile.length() > 0L && (expectedLength <= 0L || outFile.length() == expectedLength)) {
            return outFile
        }
        outFile.parentFile?.mkdirs()
        val tmpFile = File(outFile.parentFile, "${outFile.name}.part")
        if (tmpFile.exists()) tmpFile.delete()
        try {
            context.assets.open(assetPath).use { input ->
                FileOutputStream(tmpFile).use { output ->
                    val buf = ByteArray(COPY_BUFFER_BYTES)
                    while (true) {
                        val read = input.read(buf)
                        if (read <= 0) break
                        output.write(buf, 0, read)
                    }
                    output.fd.sync()
                }
            }
            if (outFile.exists()) outFile.delete()
            if (!tmpFile.renameTo(outFile)) {
                tmpFile.copyTo(outFile, overwrite = true)
                tmpFile.delete()
            }
        } catch (t: Throwable) {
            tmpFile.delete()
            throw t
        }
        return outFile
    }

    private suspend fun ensureModelsLoaded(
        speedMode: ScanSpeedMode,
        recognizerProfile: RecognizerProfile,
        enableFlipTta: Boolean
    ) {
        loadMutex.withLock {
            ensureModelsLoadedLocked(speedMode, recognizerProfile, enableFlipTta)
        }
    }

    /** Caller MUST hold [loadMutex]. */
    private fun ensureModelsLoadedLocked(
        speedMode: ScanSpeedMode,
        recognizerProfile: RecognizerProfile,
        enableFlipTta: Boolean
    ) {
        val targetDetAsset = speedMode.modelAsset
        val targetEmbKey = "${recognizerProfile.modelAsset}:${recognizerProfile.useBgr}:$enableFlipTta"
        if (detector == null || loadedDetectorAsset != targetDetAsset) {
            detector?.close()
            detector = null
            val t0 = SystemClock.elapsedRealtime()
            val detFile = ensureAssetCopiedToDisk(targetDetAsset)
            detector = ScrfdDetector(ortEnv, detFile.absolutePath)
            loadedDetectorAsset = targetDetAsset
            Log.i(TAG, "Loaded $targetDetAsset (${detFile.length()} B) in ${SystemClock.elapsedRealtime() - t0}ms")
        }
        if (embedder == null || loadedEmbedderKey != targetEmbKey) {
            embedder?.close()
            embedder = null
            val t0 = SystemClock.elapsedRealtime()
            val embFile = ensureAssetCopiedToDisk(recognizerProfile.modelAsset)
            embedder = EdgeFaceEmbedder(
                env = ortEnv,
                modelPath = embFile.absolutePath,
                useBgr = recognizerProfile.useBgr,
                enableFlipTta = enableFlipTta
            )
            loadedEmbedderKey = targetEmbKey
            Log.i(
                TAG,
                "Loaded ${recognizerProfile.modelAsset} (${embFile.length()} B, bgr=${recognizerProfile.useBgr}, flipTta=$enableFlipTta, v=${recognizerProfile.modelVersion}) in ${SystemClock.elapsedRealtime() - t0}ms"
            )
        }
    }

    private data class FrameExtractStats(
        var detMs: Long = 0L,
        var zoomMs: Long = 0L,
        var zoomRan: Boolean = false,
        var sidewaysCount: Int = 0,
        var sidewaysMs: Long = 0L,
        var embMs: Long = 0L
    )

    private fun extractFacesFromFrame(
        rgbImage: RgbImageBuffer,
        mediaStoreId: Long,
        modelVersion: Int,
        det: ScrfdDetector,
        emb: EdgeFaceEmbedder,
        videoTimestampMs: Long?,
        scoreThreshold: Float = 0.45f,
        enableFlipTta: Boolean = true,
        isExtremeRecognizer: Boolean = false,
        enableSmartZoom: Boolean = false,
        stats: FrameExtractStats? = null
    ): List<Pair<FaceEntity, FloatArray>> {
        val tDet = SystemClock.elapsedRealtime()
        var detections = det.detect(rgbImage, scoreThreshold = scoreThreshold, nmsThreshold = 0.40f)
        if (stats != null) stats.detMs = SystemClock.elapsedRealtime() - tDet

        // Pre-filter tiny/low-confidence background junk BEFORE deciding Smart Zoom
        // so garbage detections never trigger 2-4 extra 640x640 SCRFD tile passes.
        val validDets = detections.filter { d ->
            val bw = d.right - d.left
            val bh = d.bottom - d.top
            bw >= 22f && bh >= 22f && !(min(bw, bh) < 28f && d.score < 0.58f)
        }

        // Adaptive SAHI Smart Zoom Pass (Web parity):
        // Trigger tiles only on high-res group/crowd shots with real small faces.
        // Uses 2x1 horizontal on wide landscapes / 1x2 vertical on tall portraits (half the cost of 2x2).
        val minDetDim = validDets.minOfOrNull { min(it.right - it.left, it.bottom - it.top) } ?: 999f
        val needsZoom = enableSmartZoom &&
            videoTimestampMs == null &&
            max(rgbImage.width, rgbImage.height) >= 960 &&
            ((validDets.size >= 3 && minDetDim < 75f) || (validDets.size >= 6 && minDetDim < 96f))
        if (needsZoom) {
            val tZoom = SystemClock.elapsedRealtime()
            if (stats != null) stats.zoomRan = true
            val iw = rgbImage.width
            val ih = rgbImage.height
            val ar = iw.toFloat() / max(1, ih).toFloat()
            // Use 1.25 ratio cutoff so standard 4:3 (1.33) & 3:4 (0.75) phone shots run 2 tiles instead of 4
            val (tw, th, offsets) = when {
                ar >= 1.25f -> {
                    val w = (iw * 0.60f).roundToInt().coerceAtLeast(1)
                    Triple(w, ih, listOf(0 to 0, max(0, iw - w) to 0))
                }
                ar <= (1f / 1.25f) -> {
                    val h = (ih * 0.60f).roundToInt().coerceAtLeast(1)
                    Triple(iw, h, listOf(0 to 0, 0 to max(0, ih - h)))
                }
                else -> {
                    val w = (iw * 0.55f).roundToInt().coerceAtLeast(1)
                    val h = (ih * 0.55f).roundToInt().coerceAtLeast(1)
                    Triple(
                        w,
                        h,
                        listOf(
                            0 to 0,
                            max(0, iw - w) to 0,
                            0 to max(0, ih - h),
                            max(0, iw - w) to max(0, ih - h)
                        )
                    )
                }
            }
            val combined = ArrayList<DetectedFace>(validDets)
            val neededTileLen = tw * th
            if (reusableTilePixels.size != neededTileLen) {
                reusableTilePixels = IntArray(neededTileLen)
            }
            val tilePixels = reusableTilePixels
            val tileBuf = RgbImageBuffer(tw, th, tilePixels)
            for ((ox, oy) in offsets) {
                for (row in 0 until th) {
                    System.arraycopy(rgbImage.argbPixels, (oy + row) * iw + ox, tilePixels, row * tw, tw)
                }
                val tileDets = det.detect(tileBuf, scoreThreshold = scoreThreshold, nmsThreshold = 0.40f)
                for (td in tileDets) {
                    combined.add(
                        DetectedFace(
                            left = (td.left + ox).coerceIn(0f, iw.toFloat()),
                            top = (td.top + oy).coerceIn(0f, ih.toFloat()),
                            right = (td.right + ox).coerceIn(0f, iw.toFloat()),
                            bottom = (td.bottom + oy).coerceIn(0f, ih.toFloat()),
                            score = td.score,
                            keypoints = td.keypoints.map { kp -> FacePoint(kp.x + ox, kp.y + oy) }
                        )
                    )
                }
            }
            // Use IoU + IoM (Intersection over Minimum) so tile-clipped duplicate faces are always suppressed
            detections = applyFaceNms(combined, iouThreshold = 0.35f, iomThreshold = 0.55f)
            if (stats != null) stats.zoomMs = SystemClock.elapsedRealtime() - tZoom
        } else {
            detections = validDets
        }
        val w = rgbImage.width.toFloat()
        val h = rgbImage.height.toFloat()
        val results = ArrayList<Pair<FaceEntity, FloatArray>>(detections.size)

        for (d in detections) {
            val boxW = d.right - d.left
            val boxH = d.bottom - d.top
            val minDim = min(boxW, boxH)
            if (boxW < 22f || boxH < 22f) continue
            // Drop tiny low-confidence background faces BEFORE alignment/embedding to save CPU
            if (minDim < 28f && d.score < 0.58f) continue

            val (aligned, effScore, effKps) = if (videoTimestampMs == null && (boxW / max(1f, boxH)) > SIDEWAYS_AR_RETRY_THRESH) {
                val tSide = SystemClock.elapsedRealtime()
                val res = retrySidewaysAlign(rgbImage, d, det)
                if (stats != null) {
                    stats.sidewaysCount++
                    stats.sidewaysMs += SystemClock.elapsedRealtime() - tSide
                }
                res
            } else {
                Triple(FaceAligner.alignFace(rgbImage, d.keypoints), d.score, d.keypoints)
            }
            val sharpness = FaceAligner.computeLaplacianSharpness(aligned)
            // Drop extreme smeared/unrecognizable blobs before expensive embedding (variance < 12 / 400)
            if (sharpness < 0.03f && minDim < 42f) continue

            val quality = FaceAligner.computeQualityScore(
                alignedFace = aligned,
                faceWidthPx = boxW,
                faceHeightPx = boxH,
                detScore = effScore,
                keypointsPx = effKps,
                precomputedSharpness = sharpness
            )
            // Selective Flip TTA: always ON for Extreme AdaFace; for Fast MBF skip on crisp frontal shots
            val doFlip = when {
                !enableFlipTta -> false
                isExtremeRecognizer -> true
                else -> {
                    val isCrispFrontal = minDim >= 64f && quality >= 0.65f && effScore >= 0.80f &&
                        (boxW / max(1f, boxH)) <= 0.90f
                    !isCrispFrontal
                }
            }
            val tEmb = SystemClock.elapsedRealtime()
            val vector = emb.embed(aligned, useFlipTta = doFlip)
            if (stats != null) stats.embMs += SystemClock.elapsedRealtime() - tEmb

            val kp = d.keypoints
            val entity = FaceEntity(
                mediaStoreId = mediaStoreId,
                leftNorm = (d.left / w).coerceIn(0f, 1f),
                topNorm = (d.top / h).coerceIn(0f, 1f),
                rightNorm = (d.right / w).coerceIn(0f, 1f),
                bottomNorm = (d.bottom / h).coerceIn(0f, 1f),
                leftEyeX = (kp[0].x / w).coerceIn(0f, 1f),
                leftEyeY = (kp[0].y / h).coerceIn(0f, 1f),
                rightEyeX = (kp[1].x / w).coerceIn(0f, 1f),
                rightEyeY = (kp[1].y / h).coerceIn(0f, 1f),
                noseX = (kp[2].x / w).coerceIn(0f, 1f),
                noseY = (kp[2].y / h).coerceIn(0f, 1f),
                mouthLeftX = (kp[3].x / w).coerceIn(0f, 1f),
                mouthLeftY = (kp[3].y / h).coerceIn(0f, 1f),
                mouthRightX = (kp[4].x / w).coerceIn(0f, 1f),
                mouthRightY = (kp[4].y / h).coerceIn(0f, 1f),
                detScore = effScore,
                qualityScore = quality,
                embedding = EmbeddingCodec.encode(vector),
                personId = null,
                assignmentSource = FaceEntity.SOURCE_AUTO,
                isManualBox = false,
                isIgnored = false,
                modelVersion = modelVersion,
                videoTimestampMs = videoTimestampMs
            )
            results.add(entity to vector)
        }
        return results
    }

    /**
     * Rotates a padded local crop ±90° for unusually wide/horizontal detections (ar > 1.25)
     * so sideways or lying faces align upright instead of producing out-of-distribution vectors.
     */
    private fun retrySidewaysAlign(
        rgbImage: RgbImageBuffer,
        det: DetectedFace,
        detector: ScrfdDetector
    ): Triple<RgbImageBuffer, Float, List<FacePoint>> {
        val defaultAligned = FaceAligner.alignFace(rgbImage, det.keypoints)
        val iw = rgbImage.width
        val ih = rgbImage.height
        val bw = max(1f, det.right - det.left)
        val bh = max(1f, det.bottom - det.top)
        val cx = (det.left + det.right) * 0.5f
        val cy = (det.top + det.bottom) * 0.5f
        val side = max(bw, bh) * 1.9f
        val x1 = (cx - side * 0.5f).roundToInt().coerceIn(0, iw - 1)
        val y1 = (cy - side * 0.5f).roundToInt().coerceIn(0, ih - 1)
        val x2 = (cx + side * 0.5f).roundToInt().coerceIn(x1 + 1, iw)
        val y2 = (cy + side * 0.5f).roundToInt().coerceIn(y1 + 1, ih)
        val pw = x2 - x1
        val ph = y2 - y1
        if (min(pw, ph) < 32) return Triple(defaultAligned, det.score, det.keypoints)

        val patch = IntArray(pw * ph)
        for (row in 0 until ph) {
            System.arraycopy(rgbImage.argbPixels, (y1 + row) * iw + x1, patch, row * pw, pw)
        }

        var bestAligned = defaultAligned
        var bestScore = det.score
        var bestKps = det.keypoints
        var upgraded = false
        for (clockwise in booleanArrayOf(true, false)) {
            val rotated = rotatePatch90(patch, pw, ph, clockwise)
            val cands = detector.detect(rotated, scoreThreshold = 0.45f, nmsThreshold = 0.40f)
            val top = cands.firstOrNull() ?: continue
            val rar = max(1f, top.right - top.left) / max(1f, top.bottom - top.top)
            if (rar <= 1.15f && top.score >= max(0.50f, det.score - 0.05f)) {
                if (!upgraded || top.score > bestScore) {
                    bestAligned = FaceAligner.alignFace(rotated, top.keypoints)
                    bestScore = top.score
                    bestKps = top.keypoints
                    upgraded = true
                }
            }
        }
        return Triple(bestAligned, bestScore, bestKps)
    }

    private fun rotatePatch90(src: IntArray, w: Int, h: Int, clockwise: Boolean): RgbImageBuffer {
        val dst = IntArray(w * h)
        if (clockwise) {
            for (y in 0 until h) {
                for (x in 0 until w) {
                    dst[x * h + (h - 1 - y)] = src[y * w + x]
                }
            }
        } else {
            for (y in 0 until h) {
                for (x in 0 until w) {
                    dst[(w - 1 - x) * h + y] = src[y * w + x]
                }
            }
        }
        return RgbImageBuffer(h, w, dst)
    }

    private suspend fun processVideoMedia(
        media: MediaEntity,
        speedMode: ScanSpeedMode,
        recognizerProfile: RecognizerProfile,
        enableFlipTta: Boolean
    ): List<Long> {
        val modelVersion = recognizerProfile.modelVersion
        val tStart = SystemClock.elapsedRealtime()

        val retriever = MediaMetadataRetriever()
        val rawFaces = ArrayList<Pair<FaceEntity, FloatArray>>()
        try {
            retriever.setDataSource(context, Uri.parse(media.contentUri))
            val durationMs = retriever
                .extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull()
                ?.coerceAtLeast(0L)
                ?: media.durationMs.coerceAtLeast(0L)

            val timestampsMs = computeVideoKeyframeTimestamps(durationMs, MAX_VIDEO_KEYFRAMES)
            var lastProcessedThumb: FloatArray? = null
            for (tsMs in timestampsMs) {
                var frame: Bitmap? = null
                var scaled: Bitmap? = null
                try {
                    val timeUs = tsMs * 1000L
                    frame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                        ?: retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
                    if (frame == null) continue

                    val maxSide = max(frame.width, frame.height)
                    val target = if (maxSide > 1024) {
                        val scale = 1024f / maxSide.toFloat()
                        val nw = (frame.width * scale).roundToInt().coerceAtLeast(1)
                        val nh = (frame.height * scale).roundToInt().coerceAtLeast(1)
                        scaled = Bitmap.createScaledBitmap(frame, nw, nh, true)
                        scaled
                    } else {
                        frame
                    }
                    val pixels = IntArray(target.width * target.height)
                    target.getPixels(pixels, 0, target.width, 0, 0, target.width, target.height)
                    val rgb = RgbImageBuffer(target.width, target.height, pixels)

                    // Smart keyframe skip: avoid running SCRFD + embedder on near-identical still shots
                    val currThumb = computeGrayThumb32(rgb)
                    val prev = lastProcessedThumb
                    if (prev != null && computeFrameDiff(prev, currThumb) < VIDEO_STATIC_DIFF_THRESHOLD) {
                        continue
                    }
                    lastProcessedThumb = currThumb

                    val frameFaces = loadMutex.withLock {
                        ensureModelsLoadedLocked(speedMode, recognizerProfile, enableFlipTta)
                        extractFacesFromFrame(
                            rgbImage = rgb,
                            mediaStoreId = media.mediaStoreId,
                            modelVersion = modelVersion,
                            det = detector!!,
                            emb = embedder!!,
                            videoTimestampMs = tsMs,
                            enableFlipTta = enableFlipTta,
                            isExtremeRecognizer = recognizerProfile == RecognizerProfile.EXTREME_ADAFACE
                        )
                    }
                    rawFaces.addAll(frameFaces)
                } catch (t: Throwable) {
                    Log.w(TAG, "Video frame failed media=${media.mediaStoreId} ts=${tsMs}ms: ${t.message}")
                } finally {
                    if (scaled != null && scaled !== frame && !scaled.isRecycled) {
                        scaled.recycle()
                    }
                    if (frame != null && !frame.isRecycled) {
                        frame.recycle()
                    }
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Failed to open video ${media.mediaStoreId}: ${t.message}")
            mediaDao.updateFaceScanStatus(
                media.mediaStoreId,
                MediaEntity.STATUS_ERROR,
                modelVersion,
                media.dateModifiedSec
            )
            return emptyList()
        } finally {
            try {
                retriever.release()
            } catch (_: Throwable) {
            }
        }

        val deduped = deduplicateVideoFaces(rawFaces, VIDEO_DEDUP_SIM)
        val transferCands = loadTransferCandidates(media.mediaStoreId, modelVersion)
        var insertedIds: List<Long> = emptyList()
        withDbTransaction {
            faceDao.deleteAutoFacesForMedia(media.mediaStoreId, modelVersion)
            insertedIds = insertWithLabelTransfer(deduped, transferCands)
            mediaDao.updateFaceScanStatus(
                media.mediaStoreId,
                MediaEntity.STATUS_SCANNED,
                modelVersion,
                media.dateModifiedSec
            )
        }
        Log.i(
            TAG,
            "video=${media.mediaStoreId} raw=${rawFaces.size} deduped=${insertedIds.size} v=$modelVersion elapsed=${SystemClock.elapsedRealtime() - tStart}ms"
        )
        return insertedIds
    }

    private data class TransferLabel(
        val leftNorm: Float,
        val topNorm: Float,
        val rightNorm: Float,
        val bottomNorm: Float,
        val personId: Long?,
        val assignmentSource: Int,
        val videoTimestampMs: Long?,
        val blockedPersonIds: List<Long>
    )

    private suspend fun loadTransferCandidates(mediaStoreId: Long, activeModelVersion: Int): List<TransferLabel> {
        val existing = faceDao.getFacesForMedia(mediaStoreId)
            .filter { it.modelVersion != activeModelVersion && !it.isIgnored }
        if (existing.isEmpty()) return emptyList()
        val namedIds = personDao.getAllPersons().filter { it.name != null }.map { it.personId }.toHashSet()
        val candidates = ArrayList<TransferLabel>()
        for (f in existing) {
            val isNamed = f.personId != null && f.personId in namedIds
            if (f.assignmentSource == FaceEntity.SOURCE_AUTO && !isNamed) continue
            val blocked = faceDao.getNegativeConstraintsForFace(f.faceId).map { it.blockedPersonId }
            candidates.add(
                TransferLabel(
                    leftNorm = f.leftNorm,
                    topNorm = f.topNorm,
                    rightNorm = f.rightNorm,
                    bottomNorm = f.bottomNorm,
                    personId = f.personId,
                    assignmentSource = f.assignmentSource,
                    videoTimestampMs = f.videoTimestampMs,
                    blockedPersonIds = blocked
                )
            )
        }
        return candidates
    }

    private suspend fun insertWithLabelTransfer(
        faces: List<FaceEntity>,
        transferCandidates: List<TransferLabel>
    ): List<Long> {
        if (faces.isEmpty()) return emptyList()
        val autoIdsToCluster = ArrayList<Long>(faces.size)
        for (f in faces) {
            var matched: TransferLabel? = null
            var bestIou = TRANSFER_IOU_THRESHOLD
            for (cand in transferCandidates) {
                if (f.videoTimestampMs != null && cand.videoTimestampMs != null) {
                    if (abs(f.videoTimestampMs - cand.videoTimestampMs) > 1500L) continue
                }
                val iou = boxIou(
                    f.leftNorm, f.topNorm, f.rightNorm, f.bottomNorm,
                    cand.leftNorm, cand.topNorm, cand.rightNorm, cand.bottomNorm
                )
                if (iou >= bestIou) {
                    bestIou = iou
                    matched = cand
                }
            }
            val transferredSrc = if (matched != null && matched.assignmentSource != FaceEntity.SOURCE_AUTO) {
                matched.assignmentSource
            } else {
                FaceEntity.SOURCE_AUTO
            }
            val toInsert = if (matched != null) {
                f.copy(personId = matched.personId, assignmentSource = transferredSrc)
            } else {
                f
            }
            val fid = faceDao.insertFace(toInsert)
            if (matched != null) {
                for (bpid in matched.blockedPersonIds) {
                    faceDao.insertNegativeConstraint(
                        NegativeConstraintEntity(faceId = fid, blockedPersonId = bpid)
                    )
                }
            }
            if (transferredSrc == FaceEntity.SOURCE_AUTO) {
                autoIdsToCluster.add(fid)
            }
        }
        return autoIdsToCluster
    }

    /**
     * Detects and embeds all faces inside a single [media] item, saving them immediately to Room.
     * Returns newly created faceIds ready for incremental clustering.
     */
    suspend fun processSingleMedia(
        media: MediaEntity,
        speedMode: ScanSpeedMode = ScanSpeedMode.EXTREME,
        recognizerProfile: RecognizerProfile = RecognizerProfile.EXTREME_ADAFACE,
        enableFlipTta: Boolean = true,
        skipClutter: Boolean = false,
        includeVideos: Boolean = false,
        scoreThreshold: Float = 0.45f,
        skipExactDupCheck: Boolean = false,
        enableSmartZoom: Boolean = false
    ): List<Long> = withContext(Dispatchers.Default) {
        val modelVersion = recognizerProfile.modelVersion
        if (media.isTrashed || (skipClutter && MediaRepository.isClutterItem(media))) {
            mediaDao.updateFaceScanStatus(
                media.mediaStoreId,
                MediaEntity.STATUS_SKIPPED,
                modelVersion,
                media.dateModifiedSec
            )
            return@withContext emptyList()
        }
        if (media.isVideo) {
            if (!includeVideos) {
                mediaDao.updateFaceScanStatus(
                    media.mediaStoreId,
                    MediaEntity.STATUS_SKIPPED,
                    modelVersion,
                    media.dateModifiedSec
                )
                return@withContext emptyList()
            }
            return@withContext processVideoMedia(media, speedMode, recognizerProfile, enableFlipTta)
        }

        val tDecode = SystemClock.elapsedRealtime()
        val rgbImage = ImageDecoder.decodeScaledRgb(context, media.contentUri, maxDim = 1024)
        if (rgbImage == null) {
            Log.w(TAG, "Failed to decode media ${media.mediaStoreId} (${media.mimeType})")
            mediaDao.updateFaceScanStatus(
                media.mediaStoreId,
                MediaEntity.STATUS_ERROR,
                modelVersion,
                media.dateModifiedSec
            )
            return@withContext emptyList()
        }
        val decodeMs = SystemClock.elapsedRealtime() - tDecode
        val dHash = PerceptualHash.computeDHash(rgbImage)
        return@withContext processPrefetchedImage(
            media = media,
            rgbImage = rgbImage,
            dHash = dHash,
            decodeMs = decodeMs,
            speedMode = speedMode,
            recognizerProfile = recognizerProfile,
            enableFlipTta = enableFlipTta,
            scoreThreshold = scoreThreshold,
            skipExactDupCheck = skipExactDupCheck,
            enableSmartZoom = enableSmartZoom
        )
    }

    /**
     * Processes an already-decoded image (used by both [processSingleMedia] and IO prefetch pipeline),
     * committing all per-photo Room writes in one atomic transaction.
     */
    suspend fun processPrefetchedImage(
        media: MediaEntity,
        rgbImage: RgbImageBuffer,
        dHash: Long,
        decodeMs: Long,
        speedMode: ScanSpeedMode = ScanSpeedMode.EXTREME,
        recognizerProfile: RecognizerProfile = RecognizerProfile.EXTREME_ADAFACE,
        enableFlipTta: Boolean = true,
        scoreThreshold: Float = 0.45f,
        skipExactDupCheck: Boolean = false,
        enableSmartZoom: Boolean = false,
        onExactDupCloned: (() -> Unit)? = null
    ): List<Long> = withContext(Dispatchers.Default) {
        val modelVersion = recognizerProfile.modelVersion

        // Exact duplicate skip: indexed B-tree lookup on (dHash, sizeBytes) + aspect ratio match
        if (!skipExactDupCheck && dHash != 0L && media.sizeBytes > 0L) {
            val dup = mediaDao.findExactDuplicateScanned(dHash, media.sizeBytes, modelVersion, media.mediaStoreId)
            if (dup != null) {
                val currAspect = rgbImage.width.toFloat() / max(1, rgbImage.height).toFloat()
                val dupAspect = if (dup.width > 0 && dup.height > 0) {
                    dup.width.toFloat() / dup.height.toFloat()
                } else {
                    currAspect
                }
                if (abs(currAspect - dupAspect) < 0.02f) {
                    val existingLocked = faceDao.getFacesForMedia(media.mediaStoreId)
                        .filter { it.modelVersion == modelVersion && it.assignmentSource != FaceEntity.SOURCE_AUTO }
                    val cloned = faceDao.getFacesForMedia(dup.mediaStoreId)
                        .filter { it.modelVersion == modelVersion && !it.isIgnored }
                        .filter { sf ->
                            existingLocked.none { el ->
                                boxIou(
                                    sf.leftNorm, sf.topNorm, sf.rightNorm, sf.bottomNorm,
                                    el.leftNorm, el.topNorm, el.rightNorm, el.bottomNorm
                                ) >= 0.65f
                            }
                        }
                        .map { sf ->
                            sf.copy(
                                faceId = 0L,
                                mediaStoreId = media.mediaStoreId,
                                personId = null,
                                assignmentSource = FaceEntity.SOURCE_AUTO,
                                isManualBox = false,
                                videoTimestampMs = null
                            )
                        }
                    var clonedIds: List<Long> = emptyList()
                    withDbTransaction {
                        mediaDao.updateDHash(media.mediaStoreId, dHash)
                        faceDao.deleteAutoFacesForMedia(media.mediaStoreId, modelVersion)
                        clonedIds = if (cloned.isNotEmpty()) faceDao.insertFaces(cloned) else emptyList()
                        mediaDao.updateFaceScanStatus(
                            media.mediaStoreId,
                            MediaEntity.STATUS_SCANNED,
                            modelVersion,
                            media.dateModifiedSec
                        )
                    }
                    onExactDupCloned?.invoke()
                    Log.i(TAG, "media=${media.mediaStoreId} exact dup of ${dup.mediaStoreId} cloned=${clonedIds.size} faces v=$modelVersion")
                    return@withContext clonedIds
                }
            }
        }

        // Preserve other model versions and user-confirmed/manual faces
        val transferCands = loadTransferCandidates(media.mediaStoreId, modelVersion)

        val tWork = SystemClock.elapsedRealtime()
        val stats = FrameExtractStats()
        val extracted = loadMutex.withLock {
            ensureModelsLoadedLocked(speedMode, recognizerProfile, enableFlipTta)
            extractFacesFromFrame(
                rgbImage = rgbImage,
                mediaStoreId = media.mediaStoreId,
                modelVersion = modelVersion,
                det = detector!!,
                emb = embedder!!,
                videoTimestampMs = null,
                scoreThreshold = scoreThreshold,
                enableFlipTta = enableFlipTta,
                isExtremeRecognizer = recognizerProfile == RecognizerProfile.EXTREME_ADAFACE,
                enableSmartZoom = enableSmartZoom,
                stats = stats
            )
        }
        val newFaces = extracted.map { it.first }
        var insertedIds: List<Long> = emptyList()
        withDbTransaction {
            mediaDao.updateDHash(media.mediaStoreId, dHash)
            faceDao.deleteAutoFacesForMedia(media.mediaStoreId, modelVersion)
            insertedIds = insertWithLabelTransfer(newFaces, transferCands)
            mediaDao.updateFaceScanStatus(
                media.mediaStoreId,
                MediaEntity.STATUS_SCANNED,
                modelVersion,
                media.dateModifiedSec
            )
        }
        val workMs = SystemClock.elapsedRealtime() - tWork
        Log.i(
            TAG,
            "media=${media.mediaStoreId} (${rgbImage.width}x${rgbImage.height}) faces=${insertedIds.size} v=$modelVersion decode=${decodeMs}ms work=${workMs}ms [det=${stats.detMs} zoom=${stats.zoomMs}(${if (stats.zoomRan) 1 else 0}) side=${stats.sidewaysMs}(${stats.sidewaysCount}) emb=${stats.embMs}]"
        )
        return@withContext insertedIds
    }

    suspend fun addManualFaceTag(
        media: MediaEntity,
        leftNorm: Float,
        topNorm: Float,
        rightNorm: Float,
        bottomNorm: Float,
        targetPersonId: Long?,
        newPersonName: String?,
        strictness: StrictnessLevel,
        speedMode: ScanSpeedMode = ScanSpeedMode.EXTREME,
        recognizerProfile: RecognizerProfile = RecognizerProfile.EXTREME_ADAFACE,
        enableFlipTta: Boolean = true
    ): Long? = withContext(Dispatchers.Default) {
        val rgbImage = ImageDecoder.decodeScaledRgb(context, media.contentUri, maxDim = 1024)
            ?: return@withContext null

        val l = min(leftNorm, rightNorm).coerceIn(0f, 1f)
        val t = min(topNorm, bottomNorm).coerceIn(0f, 1f)
        val r = max(leftNorm, rightNorm).coerceIn(0f, 1f)
        val b = max(topNorm, bottomNorm).coerceIn(0f, 1f)

        val crop = FaceAligner.cropSimpleBox(
            rgbImage,
            l * rgbImage.width,
            t * rgbImage.height,
            r * rgbImage.width,
            b * rgbImage.height
        )
        val vector = loadMutex.withLock {
            ensureModelsLoadedLocked(speedMode, recognizerProfile, enableFlipTta)
            embedder!!.embed(crop)
        }

        val personId = targetPersonId ?: personDao.insertPerson(
            PersonEntity(name = newPersonName?.trim()?.takeIf { it.isNotEmpty() })
        )

        val faceId = faceDao.insertFace(
            FaceEntity(
                mediaStoreId = media.mediaStoreId,
                leftNorm = l,
                topNorm = t,
                rightNorm = r,
                bottomNorm = b,
                leftEyeX = l + (r - l) * 0.35f,
                leftEyeY = t + (b - t) * 0.42f,
                rightEyeX = l + (r - l) * 0.65f,
                rightEyeY = t + (b - t) * 0.42f,
                noseX = (l + r) * 0.5f,
                noseY = t + (b - t) * 0.58f,
                mouthLeftX = l + (r - l) * 0.38f,
                mouthLeftY = t + (b - t) * 0.78f,
                mouthRightX = l + (r - l) * 0.62f,
                mouthRightY = t + (b - t) * 0.78f,
                detScore = 1.0f,
                qualityScore = 0.75f,
                embedding = EmbeddingCodec.encode(vector),
                personId = personId,
                assignmentSource = FaceEntity.SOURCE_MANUAL_TAG,
                isManualBox = true,
                isIgnored = false,
                modelVersion = recognizerProfile.modelVersion
            )
        )
        clusteringManager.reclusterAll(strictness, recognizerProfile.modelVersion)
        faceId
    }

    companion object {
        private const val TAG = "FaceEngine"
        private const val COPY_BUFFER_BYTES = 64 * 1024
        const val MODEL_VERSION = 2
        const val EMBEDDER_USE_BGR = true
        const val ENABLE_FLIP_TTA = true
        const val MAX_VIDEO_KEYFRAMES = 6
        const val VIDEO_DEDUP_SIM = 0.62f
        const val VIDEO_STATIC_DIFF_THRESHOLD = 6.0f
        const val TRANSFER_IOU_THRESHOLD = 0.65f
        const val SIDEWAYS_AR_RETRY_THRESH = 1.25f

        fun boxIou(
            aLeft: Float, aTop: Float, aRight: Float, aBottom: Float,
            bLeft: Float, bTop: Float, bRight: Float, bBottom: Float
        ): Float {
            val ix1 = max(aLeft, bLeft)
            val iy1 = max(aTop, bTop)
            val ix2 = min(aRight, bRight)
            val iy2 = min(aBottom, bBottom)
            val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
            if (inter <= 0f) return 0f
            val areaA = max(0f, aRight - aLeft) * max(0f, aBottom - aTop)
            val areaB = max(0f, bRight - bLeft) * max(0f, bBottom - bTop)
            return inter / max(1e-6f, areaA + areaB - inter)
        }

        private fun applyFaceNms(
            boxes: List<DetectedFace>,
            iouThreshold: Float,
            iomThreshold: Float = 0f
        ): List<DetectedFace> {
            if (boxes.size <= 1) return boxes
            val sorted = boxes.sortedByDescending { it.score }
            val suppressed = BooleanArray(sorted.size)
            val kept = ArrayList<DetectedFace>(sorted.size)
            for (i in sorted.indices) {
                if (suppressed[i]) continue
                val a = sorted[i]
                val areaA = max(1e-6f, (a.right - a.left) * (a.bottom - a.top))
                kept.add(a)
                for (j in (i + 1) until sorted.size) {
                    if (suppressed[j]) continue
                    val b = sorted[j]
                    val ix1 = max(a.left, b.left)
                    val iy1 = max(a.top, b.top)
                    val ix2 = min(a.right, b.right)
                    val iy2 = min(a.bottom, b.bottom)
                    val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
                    if (inter <= 0f) continue
                    val areaB = max(1e-6f, (b.right - b.left) * (b.bottom - b.top))
                    val iou = inter / max(1e-6f, areaA + areaB - inter)
                    val iom = inter / min(areaA, areaB)
                    if (iou > iouThreshold || (iomThreshold > 0f && iom > iomThreshold)) {
                        suppressed[j] = true
                    }
                }
            }
            return kept
        }

        /**
         * Returns up to [maxFrames] keyframe timestamps evenly distributed across [8%, 92%]
         * of the video duration, using fewer frames for short clips to save CPU.
         */
        fun computeVideoKeyframeTimestamps(
            durationMs: Long,
            maxFrames: Int = MAX_VIDEO_KEYFRAMES
        ): List<Long> {
            if (durationMs <= 0L) return listOf(0L)
            val dynamicCap = when {
                durationMs < 4_000L -> min(maxFrames, 3)
                durationMs < 10_000L -> min(maxFrames, 4)
                else -> maxFrames
            }
            val n = dynamicCap.coerceAtLeast(1)
            if (n == 1) return listOf(durationMs / 2L)
            val start = durationMs * 0.08
            val end = durationMs * 0.92
            return (0 until n).map { i ->
                (start + (end - start) * i / (n - 1)).roundToLong().coerceIn(0L, durationMs)
            }.distinct()
        }

        internal fun computeGrayThumb32(image: RgbImageBuffer): FloatArray {
            val size = 32
            val out = FloatArray(size * size)
            val w = image.width
            val h = image.height
            val pixels = image.argbPixels
            for (y in 0 until size) {
                val sy = (y * h / size).coerceIn(0, h - 1)
                val row = sy * w
                for (x in 0 until size) {
                    val sx = (x * w / size).coerceIn(0, w - 1)
                    val p = pixels[row + sx]
                    val r = (p ushr 16) and 0xFF
                    val g = (p ushr 8) and 0xFF
                    val b = p and 0xFF
                    out[y * size + x] = 0.299f * r + 0.587f * g + 0.114f * b
                }
            }
            return out
        }

        internal fun computeFrameDiff(prev: FloatArray, curr: FloatArray): Float {
            val n = min(prev.size, curr.size)
            if (n == 0) return Float.MAX_VALUE
            var sum = 0f
            for (i in 0 until n) {
                sum += abs(curr[i] - prev[i])
            }
            return sum / n.toFloat()
        }

        /**
         * Deduplicates same-person detections across video keyframes by cosine similarity,
         * keeping the highest quality face for each person.
         */
        fun deduplicateVideoFaces(
            facesWithVectors: List<Pair<FaceEntity, FloatArray>>,
            simThreshold: Float = VIDEO_DEDUP_SIM
        ): List<FaceEntity> {
            val sorted = facesWithVectors.sortedByDescending { it.first.qualityScore }
            val kept = ArrayList<Pair<FaceEntity, FloatArray>>()
            for (cand in sorted) {
                val isDup = kept.any {
                    EdgeFaceEmbedder.cosineSimilarity(cand.second, it.second) >= simThreshold
                }
                if (!isDup) {
                    kept.add(cand)
                }
            }
            return kept.map { it.first }
        }
    }
}
