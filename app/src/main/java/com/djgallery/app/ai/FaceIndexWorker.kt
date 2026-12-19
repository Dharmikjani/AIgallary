package com.djgallery.app.ai

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.os.Build
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.djgallery.app.DJGalleryApplication
import com.djgallery.app.data.local.MediaEntity
import kotlinx.coroutines.CancellationException

class FaceIndexWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val app = applicationContext as DJGalleryApplication
        val mediaDao = app.database.mediaDao()
        val faceEngine = app.faceEngine
        val clustering = app.faceEngine.clusteringManager
        val prefs = app.preferences

        prefs.setLastScanError(null)
        ensureNotificationChannel()
        try {
            setForeground(createForegroundInfo(0))
        } catch (_: Throwable) {
            // Foreground promotion may be deferred on Android 14+ without notification permission
        }

        // Load ONNX models upfront so any asset/runtime issue surfaces clearly
        try {
            faceEngine.warmupModels(prefs.settings.value.scanSpeedMode)
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            val msg = "Model load failed: ${t.message ?: t.javaClass.simpleName}"
            Log.e(TAG, msg, t)
            prefs.setLastScanError(msg)
            return Result.failure(Data.Builder().putString(KEY_ERROR, msg).build())
        }

        var totalProcessed = 0
        var totalNewFaces = 0

        return try {
            if (mediaDao.getPendingForFaceScan(FaceEngine.MODEL_VERSION, 1).isEmpty()) {
                app.mediaRepository.syncWithMediaStore()
            }

            while (!isStopped) {
                val batch = mediaDao.getPendingForFaceScan(
                    modelVersion = FaceEngine.MODEL_VERSION,
                    limit = BATCH_SIZE
                )
                if (batch.isEmpty()) break

                val batchNewFaces = ArrayList<Long>()
                for (item in batch) {
                    if (isStopped) break
                    try {
                        val currentSettings = prefs.settings.value
                        val newIds = faceEngine.processSingleMedia(
                            media = item,
                            speedMode = currentSettings.scanSpeedMode,
                            skipClutter = currentSettings.skipClutterInFaceScan
                        )
                        batchNewFaces.addAll(newIds)
                        totalNewFaces += newIds.size
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (t: Throwable) {
                        Log.w(TAG, "Skipping media ${item.mediaStoreId}: ${t.message}")
                        mediaDao.updateFaceScanStatus(
                            item.mediaStoreId,
                            MediaEntity.STATUS_ERROR,
                            FaceEngine.MODEL_VERSION,
                            item.dateModifiedSec
                        )
                    }
                    totalProcessed++
                    if (totalProcessed % 5 == 0) {
                        setProgress(Data.Builder().putInt(KEY_PROCESSED, totalProcessed).build())
                        try {
                            setForeground(createForegroundInfo(totalProcessed))
                        } catch (_: Throwable) {
                        }
                    }
                }

                if (batchNewFaces.isNotEmpty()) {
                    clustering.assignNewFacesIncremental(
                        newFaceIds = batchNewFaces,
                        strictness = prefs.settings.value.strictness
                    )
                }
            }

            if (!isStopped && totalNewFaces > 0) {
                clustering.reclusterAll(prefs.settings.value.strictness)
            }

            Result.success(Data.Builder().putInt(KEY_PROCESSED, totalProcessed).build())
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            val msg = "Scan error: ${t.message ?: t.javaClass.simpleName}"
            Log.e(TAG, msg, t)
            prefs.setLastScanError(msg)
            Result.failure(Data.Builder().putString(KEY_ERROR, msg).build())
        }
    }

    private fun createForegroundInfo(processed: Int): ForegroundInfo {
        val text = if (processed == 0) {
            "Starting offline face scan..."
        } else {
            "Scanned $processed photos locally"
        }
        val notification = NotificationCompat.Builder(applicationContext, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_gallery)
            .setContentTitle("DJ Gallery — Offline People Scan")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(0, 0, processed == 0)
            .build()

        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ForegroundInfo(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            )
        } else {
            ForegroundInfo(NOTIFICATION_ID, notification)
        }
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val manager = applicationContext.getSystemService(NotificationManager::class.java)
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Offline Face Indexing",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Shows progress while grouping faces offline on-device"
            }
            manager?.createNotificationChannel(channel)
        }
    }

    companion object {
        private const val TAG = "FaceIndexWorker"
        const val WORK_NAME = "dj_gallery_face_index_work"
        const val KEY_PROCESSED = "processed_count"
        const val KEY_ERROR = "scan_error"
        private const val CHANNEL_ID = "face_index_channel"
        private const val NOTIFICATION_ID = 4201
        private const val BATCH_SIZE = 10

        fun enqueue(context: Context, requireCharging: Boolean, replaceExisting: Boolean = false) {
            val constraints = if (requireCharging) {
                Constraints.Builder().setRequiresCharging(true).build()
            } else {
                Constraints.NONE
            }

            val request = OneTimeWorkRequestBuilder<FaceIndexWorker>()
                .setConstraints(constraints)
                .build()

            WorkManager.getInstance(context).enqueueUniqueWork(
                WORK_NAME,
                if (replaceExisting) ExistingWorkPolicy.REPLACE else ExistingWorkPolicy.KEEP,
                request
            )
        }

        fun cancel(context: Context) {
            WorkManager.getInstance(context).cancelUniqueWork(WORK_NAME)
        }
    }
}
