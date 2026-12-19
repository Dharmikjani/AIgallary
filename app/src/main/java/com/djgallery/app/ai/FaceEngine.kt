package com.djgallery.app.ai

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.djgallery.app.data.local.EmbeddingCodec
import com.djgallery.app.data.local.FaceDao
import com.djgallery.app.data.local.FaceEntity
import com.djgallery.app.data.local.MediaDao
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.local.PersonDao
import com.djgallery.app.data.local.PersonEntity
import com.djgallery.app.data.media.MediaRepository
import com.djgallery.app.data.prefs.ScanSpeedMode
import com.djgallery.app.data.prefs.StrictnessLevel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min

class FaceEngine(
    private val context: Context,
    private val mediaDao: MediaDao,
    private val faceDao: FaceDao,
    private val personDao: PersonDao,
    val clusteringManager: FaceClusteringManager
) {
    private val loadMutex = Mutex()
    private val ortEnv: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }

    @Volatile
    private var detector: ScrfdDetector? = null

    @Volatile
    private var loadedDetectorAsset: String? = null

    @Volatile
    private var embedder: EdgeFaceEmbedder? = null

    suspend fun warmupModels(speedMode: ScanSpeedMode = ScanSpeedMode.EXTREME) =
        withContext(Dispatchers.Default) {
            ensureModelsLoaded(speedMode)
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

    private suspend fun ensureModelsLoaded(speedMode: ScanSpeedMode) {
        val targetAsset = speedMode.modelAsset
        if (detector != null && loadedDetectorAsset == targetAsset && embedder != null) return
        loadMutex.withLock {
            if (detector == null || loadedDetectorAsset != targetAsset) {
                detector?.close()
                detector = null
                val t0 = SystemClock.elapsedRealtime()
                val detFile = ensureAssetCopiedToDisk(targetAsset)
                detector = ScrfdDetector(ortEnv, detFile.absolutePath)
                loadedDetectorAsset = targetAsset
                Log.i(TAG, "Loaded $targetAsset (${detFile.length()} B) in ${SystemClock.elapsedRealtime() - t0}ms")
            }
            if (embedder == null) {
                val t0 = SystemClock.elapsedRealtime()
                val embFile = ensureAssetCopiedToDisk(EMBEDDER_ASSET)
                embedder = EdgeFaceEmbedder(
                    env = ortEnv,
                    modelPath = embFile.absolutePath,
                    useBgr = EMBEDDER_USE_BGR,
                    enableFlipTta = ENABLE_FLIP_TTA
                )
                Log.i(
                    TAG,
                    "Loaded $EMBEDDER_ASSET (${embFile.length()} B, bgr=$EMBEDDER_USE_BGR, flipTta=$ENABLE_FLIP_TTA) in ${SystemClock.elapsedRealtime() - t0}ms"
                )
            }
        }
    }

    /**
     * Detects and embeds all faces inside a single [media] item, saving them immediately to Room.
     * Returns newly created faceIds ready for incremental clustering.
     */
    suspend fun processSingleMedia(
        media: MediaEntity,
        speedMode: ScanSpeedMode = ScanSpeedMode.EXTREME,
        skipClutter: Boolean = false
    ): List<Long> = withContext(Dispatchers.Default) {
        if (media.isVideo || media.isTrashed || (skipClutter && MediaRepository.isClutterItem(media))) {
            mediaDao.updateFaceScanStatus(
                media.mediaStoreId,
                MediaEntity.STATUS_SKIPPED,
                MODEL_VERSION,
                media.dateModifiedSec
            )
            return@withContext emptyList()
        }

        val tDecode = SystemClock.elapsedRealtime()
        val rgbImage = ImageDecoder.decodeScaledRgb(context, media.contentUri, maxDim = 1024)
        if (rgbImage == null) {
            Log.w(TAG, "Failed to decode media ${media.mediaStoreId} (${media.mimeType})")
            mediaDao.updateFaceScanStatus(
                media.mediaStoreId,
                MediaEntity.STATUS_ERROR,
                MODEL_VERSION,
                media.dateModifiedSec
            )
            return@withContext emptyList()
        }
        val decodeMs = SystemClock.elapsedRealtime() - tDecode

        ensureModelsLoaded(speedMode)
        val det = detector!!
        val emb = embedder!!

        val tDet = SystemClock.elapsedRealtime()
        val detections = det.detect(rgbImage, scoreThreshold = 0.45f, nmsThreshold = 0.40f)
        val detMs = SystemClock.elapsedRealtime() - tDet
        val w = rgbImage.width.toFloat()
        val h = rgbImage.height.toFloat()

        // Preserve manual user boxes if re-scanning
        faceDao.deleteAutoFacesForMedia(media.mediaStoreId)

        val tEmb = SystemClock.elapsedRealtime()
        val newFaces = ArrayList<FaceEntity>(detections.size)
        for (d in detections) {
            val boxW = d.right - d.left
            val boxH = d.bottom - d.top
            if (boxW < 22f || boxH < 22f) continue

            val aligned = FaceAligner.alignFace(rgbImage, d.keypoints)
            val quality = FaceAligner.computeQualityScore(
                alignedFace = aligned,
                faceWidthPx = boxW,
                faceHeightPx = boxH,
                detScore = d.score,
                keypointsPx = d.keypoints
            )
            val vector = emb.embed(aligned)
            val tinyBackground = min(boxW, boxH) < 28f && d.score < 0.58f

            val kp = d.keypoints
            newFaces.add(
                FaceEntity(
                    mediaStoreId = media.mediaStoreId,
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
                    detScore = d.score,
                    qualityScore = quality,
                    embedding = EmbeddingCodec.encode(vector),
                    personId = null,
                    assignmentSource = FaceEntity.SOURCE_AUTO,
                    isManualBox = false,
                    isIgnored = tinyBackground,
                    modelVersion = MODEL_VERSION
                )
            )
        }

        val insertedIds = if (newFaces.isNotEmpty()) {
            faceDao.insertFaces(newFaces)
        } else {
            emptyList()
        }
        val embMs = SystemClock.elapsedRealtime() - tEmb
        Log.i(
            TAG,
            "media=${media.mediaStoreId} (${rgbImage.width}x${rgbImage.height}) faces=${insertedIds.size} decode=${decodeMs}ms det=${detMs}ms emb=${embMs}ms"
        )

        mediaDao.updateFaceScanStatus(
            media.mediaStoreId,
            MediaEntity.STATUS_SCANNED,
            MODEL_VERSION,
            media.dateModifiedSec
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
        speedMode: ScanSpeedMode = ScanSpeedMode.EXTREME
    ): Long? = withContext(Dispatchers.Default) {
        val rgbImage = ImageDecoder.decodeScaledRgb(context, media.contentUri, maxDim = 1024)
            ?: return@withContext null
        ensureModelsLoaded(speedMode)
        val emb = embedder!!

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
        val vector = emb.embed(crop)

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
                modelVersion = MODEL_VERSION
            )
        )
        clusteringManager.reclusterAll(strictness)
        faceId
    }

    companion object {
        private const val TAG = "FaceEngine"
        private const val COPY_BUFFER_BYTES = 64 * 1024
        const val MODEL_VERSION = 2
        const val EMBEDDER_ASSET = "models/adaface_ir_101.onnx"
        const val EMBEDDER_USE_BGR = true
        const val ENABLE_FLIP_TTA = true
    }
}
