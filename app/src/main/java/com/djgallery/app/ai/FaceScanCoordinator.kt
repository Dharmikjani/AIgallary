package com.djgallery.app.ai

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import com.djgallery.app.data.local.MediaDao
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.prefs.AppPreferences
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.Locale

data class ScanMetrics(
    val photosPerSec: Float = 0f,
    val etaText: String? = null
)

/**
 * Runs offline face indexing immediately on [Dispatchers.Default] with live photos/sec & ETA
 * metrics and a persistent foreground service notification so scanning continues smoothly when
 * the app is minimized on Galaxy M14 5G.
 */
class FaceScanCoordinator(
    private val context: Context,
    private val mediaDao: MediaDao,
    private val faceEngine: FaceEngine,
    private val preferences: AppPreferences
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var scanJob: Job? = null

    private val _isScanning = MutableStateFlow(false)
    val isScanning: StateFlow<Boolean> = _isScanning.asStateFlow()

    private val _statusMessage = MutableStateFlow<String?>(null)
    val statusMessage: StateFlow<String?> = _statusMessage.asStateFlow()

    private val _metrics = MutableStateFlow(ScanMetrics())
    val metrics: StateFlow<ScanMetrics> = _metrics.asStateFlow()

    fun startScan(forceImmediate: Boolean = false) {
        if (scanJob?.isActive == true) return
        val settings = preferences.settings.value

        if (!forceImmediate && settings.requireCharging && !isDeviceCharging()) {
            FaceIndexWorker.enqueue(context, requireCharging = true, replaceExisting = false)
            _statusMessage.value = "Waiting for charger..."
            return
        }

        FaceIndexWorker.cancel(context)
        preferences.setLastScanError(null)
        _isScanning.value = true
        _metrics.value = ScanMetrics()
        _statusMessage.value = "Loading ${settings.recognizerProfile.label} model..."
        FaceScanForegroundService.start(context, "Loading offline face model...")

        scanJob = scope.launch {
            var totalNewFaces = 0
            var processedCount = 0
            try {
                Log.i(
                    TAG,
                    "Scan started (det=${settings.scanSpeedMode}, rec=${settings.recognizerProfile}, flipTta=${settings.enableFlipTta}, videos=${settings.includeVideosInFaceScan}, forceImmediate=$forceImmediate)"
                )
                faceEngine.warmupModels(
                    speedMode = settings.scanSpeedMode,
                    recognizerProfile = settings.recognizerProfile,
                    enableFlipTta = settings.enableFlipTta
                )
                val scanStartMs = SystemClock.elapsedRealtime()
                _statusMessage.value = "Scanning media..."

                while (true) {
                    val currentSettings = preferences.settings.value
                    val activeModelVersion = currentSettings.recognizerProfile.modelVersion
                    val batch = mediaDao.getPendingForFaceScan(
                        modelVersion = activeModelVersion,
                        includeVideos = currentSettings.includeVideosInFaceScan,
                        limit = BATCH_SIZE
                    )
                    if (batch.isEmpty()) break

                    val batchNewFaces = ArrayList<Long>()
                    for (item in batch) {
                        try {
                            val newIds = faceEngine.processSingleMedia(
                                media = item,
                                speedMode = currentSettings.scanSpeedMode,
                                recognizerProfile = currentSettings.recognizerProfile,
                                enableFlipTta = currentSettings.enableFlipTta,
                                skipClutter = currentSettings.skipClutterInFaceScan,
                                includeVideos = currentSettings.includeVideosInFaceScan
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
                                activeModelVersion,
                                item.dateModifiedSec
                            )
                        }

                        processedCount++
                        val elapsedSec = ((SystemClock.elapsedRealtime() - scanStartMs) / 1000f).coerceAtLeast(0.5f)
                        val pps = processedCount / elapsedSec
                        val remaining = mediaDao.countPendingImages(
                            modelVersion = activeModelVersion,
                            includeVideos = currentSettings.includeVideosInFaceScan
                        )
                        val eta = formatEta(remaining, pps)
                        _metrics.value = ScanMetrics(photosPerSec = pps, etaText = eta)

                        if (processedCount % 5 == 0 || remaining == 0) {
                            val notifText = if (eta != null) {
                                "Scanned $processedCount • $totalNewFaces faces • $eta"
                            } else {
                                "Scanned $processedCount • $totalNewFaces faces"
                            }
                            FaceScanForegroundService.updateNotification(context, notifText)
                        }

                        // Thermal throttling: cool down automatically if the phone warms up
                        val cooldownMs = getThermalCooldownMs(context)
                        if (cooldownMs > 0L) {
                            _statusMessage.value = "Cooling down device..."
                            delay(cooldownMs)
                            _statusMessage.value = "Scanning media..."
                        }
                    }

                    if (batchNewFaces.isNotEmpty()) {
                        faceEngine.clusteringManager.assignNewFacesIncremental(
                            newFaceIds = batchNewFaces,
                            strictness = currentSettings.strictness,
                            modelVersion = activeModelVersion
                        )
                    }
                }

                if (totalNewFaces > 0) {
                    val finalSettings = preferences.settings.value
                    _statusMessage.value = "Grouping faces..."
                    FaceScanForegroundService.updateNotification(context, "Grouping detected faces...")
                    faceEngine.clusteringManager.reclusterAll(
                        strictness = finalSettings.strictness,
                        modelVersion = finalSettings.recognizerProfile.modelVersion
                    )
                }
                _statusMessage.value = null
            } catch (ce: CancellationException) {
                _statusMessage.value = "Paused"
                throw ce
            } catch (t: Throwable) {
                val msg = "Scan failed: ${t.message ?: t.javaClass.simpleName}"
                Log.e(TAG, msg, t)
                preferences.setLastScanError(msg)
                _statusMessage.value = null
            } finally {
                faceEngine.clusteringManager.clearIncrementalCache()
                _isScanning.value = false
                _metrics.value = ScanMetrics()
                FaceScanForegroundService.stop(context)
            }
        }
    }

    fun pauseScan() {
        scanJob?.cancel()
        scanJob = null
        FaceIndexWorker.cancel(context)
        FaceScanForegroundService.stop(context)
        _isScanning.value = false
        _metrics.value = ScanMetrics()
        _statusMessage.value = "Paused"
    }

    private fun formatEta(remaining: Int, photosPerSec: Float): String? {
        if (remaining <= 0 || photosPerSec <= 0.05f) return null
        val secs = (remaining / photosPerSec).toInt().coerceAtLeast(1)
        return when {
            secs < 60 -> "~${secs}s left"
            secs < 3600 -> "~${secs / 60}m ${secs % 60}s left"
            else -> String.format(Locale.US, "~%dh %dm left", secs / 3600, (secs % 3600) / 60)
        }
    }

    private fun isDeviceCharging(): Boolean {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        return status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
    }

    private companion object {
        const val TAG = "FaceScanCoordinator"
        const val BATCH_SIZE = 10
    }
}

internal fun getThermalCooldownMs(context: Context): Long {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return 0L
    val pm = context.getSystemService(PowerManager::class.java) ?: return 0L
    return when {
        pm.currentThermalStatus >= PowerManager.THERMAL_STATUS_CRITICAL -> 4000L
        pm.currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE -> 1500L
        pm.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE -> 400L
        else -> 0L
    }
}
