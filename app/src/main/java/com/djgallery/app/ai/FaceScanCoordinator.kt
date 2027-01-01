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
import com.djgallery.app.data.media.MediaRepository
import com.djgallery.app.data.prefs.AppPreferences
import com.djgallery.app.data.prefs.ScanSpeedMode
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.Locale

data class ScanMetrics(
    val photosPerSec: Float = 0f,
    val etaText: String? = null,
    val batteryTempC: Float? = null,
    val skippedClutterCount: Int = 0,
    val exactDupsClonedCount: Int = 0,
    val scannedInSession: Int = 0,
    val facesInSession: Int = 0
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
    @Volatile
    private var activeScanGeneration: Long = 0L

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

        val preScanHeat = checkOverheatStop(context, bypassCache = true)
        if (preScanHeat.shouldStop) {
            val msg = preScanHeat.message ?: "Stopped: battery exceeded 45°C."
            Log.w(TAG, msg)
            preferences.setLastScanError(msg)
            _statusMessage.value = "Stopped (over 45°C)"
            return
        }

        FaceIndexWorker.cancel(context)
        preferences.setLastScanError(null)
        _isScanning.value = true
        _metrics.value = ScanMetrics()
        _statusMessage.value = "Loading ${settings.recognizerProfile.label} model..."
        FaceScanForegroundService.start(context, "Loading offline face model...")

        scanJob = scope.launch {
            val myGen = ++activeScanGeneration
            var totalNewFaces = 0
            var processedCount = 0
            var skippedClutterCount = 0
            var exactDupsClonedCount = 0
            try {
                val initBatTemp = readBatteryTempC(context)
                val initOsThermal = readOsThermalStatus(context)
                Log.i(
                    TAG,
                    "Scan started (det=${settings.scanSpeedMode}, rec=${settings.recognizerProfile}, flipTta=${settings.enableFlipTta}, smartZoom=${settings.enableSmartZoom}, skipClutter=${settings.skipClutterInFaceScan}, videos=${settings.includeVideosInFaceScan}, bat=${initBatTemp ?: "?"}C, osThermal=$initOsThermal, forceImmediate=$forceImmediate)"
                )
                faceEngine.warmupModels(
                    speedMode = settings.scanSpeedMode,
                    recognizerProfile = settings.recognizerProfile,
                    enableFlipTta = settings.enableFlipTta
                )
                val scanStartMs = SystemClock.elapsedRealtime()
                val recentTimestampsMs = ArrayDeque<Long>(ETA_WINDOW_SIZE + 1)
                var lastIncludeVideos = settings.includeVideosInFaceScan
                var remainingCount = mediaDao.countPendingImages(
                    modelVersion = settings.recognizerProfile.modelVersion,
                    includeVideos = lastIncludeVideos
                )
                val bulkScanMode = remainingCount > BULK_SCAN_THRESHOLD
                var overheatStopped = false
                _statusMessage.value = "Scanning media..."

                while (true) {
                    val currentSettings = preferences.settings.value
                    val activeModelVersion = currentSettings.recognizerProfile.modelVersion
                    if (currentSettings.includeVideosInFaceScan != lastIncludeVideos) {
                        lastIncludeVideos = currentSettings.includeVideosInFaceScan
                        remainingCount = mediaDao.countPendingImages(activeModelVersion, lastIncludeVideos)
                    }
                    val batch = mediaDao.getPendingForFaceScan(
                        modelVersion = activeModelVersion,
                        includeVideos = currentSettings.includeVideosInFaceScan,
                        limit = BATCH_SIZE
                    )
                    if (batch.isEmpty()) break

                    val batchNewFaces = ArrayList<Long>()
                    val skipClutter = currentSettings.skipClutterInFaceScan
                    val includeVideos = currentSettings.includeVideosInFaceScan

                    // Overlap IO/image decode + dHash with ONNX inference using a bounded 2-frame channel
                    coroutineScope {
                        val prefetchChannel = Channel<PrefetchedMedia>(capacity = PREFETCH_CAPACITY)
                        launch(Dispatchers.IO) {
                            try {
                                for (item in batch) {
                                    if (item.isTrashed || (skipClutter && MediaRepository.isClutterItem(item))) {
                                        prefetchChannel.send(
                                            PrefetchedMedia(item, skipStatus = MediaEntity.STATUS_SKIPPED, isClutterSkip = true)
                                        )
                                    } else if (item.isVideo) {
                                        if (!includeVideos) {
                                            prefetchChannel.send(PrefetchedMedia(item, skipStatus = MediaEntity.STATUS_SKIPPED))
                                        } else {
                                            prefetchChannel.send(PrefetchedMedia(item))
                                        }
                                    } else {
                                        val prefetchedItem = try {
                                            val t0 = SystemClock.elapsedRealtime()
                                            val rgb = ImageDecoder.decodeScaledRgb(context, item.contentUri, maxDim = 1024)
                                            val dHash = if (rgb != null) PerceptualHash.computeDHash(rgb) else 0L
                                            val decodeMs = SystemClock.elapsedRealtime() - t0
                                            PrefetchedMedia(
                                                media = item,
                                                rgbImage = rgb,
                                                dHash = dHash,
                                                decodeMs = decodeMs,
                                                skipStatus = if (rgb == null) MediaEntity.STATUS_ERROR else null
                                            )
                                        } catch (ce: CancellationException) {
                                            throw ce
                                        } catch (t: Throwable) {
                                            Log.w(TAG, "Prefetch decode failed ${item.mediaStoreId}: ${t.message}")
                                            PrefetchedMedia(item, skipStatus = MediaEntity.STATUS_ERROR)
                                        }
                                        prefetchChannel.send(prefetchedItem)
                                    }
                                }
                            } finally {
                                prefetchChannel.close()
                            }
                        }

                        for (prefetched in prefetchChannel) {
                            val item = prefetched.media
                            try {
                                val newIds = when {
                                    prefetched.skipStatus != null -> {
                                        if (prefetched.isClutterSkip) {
                                            skippedClutterCount++
                                        }
                                        if (prefetched.skipStatus == MediaEntity.STATUS_ERROR) {
                                            Log.w(TAG, "Failed to decode media ${item.mediaStoreId} (${item.mimeType})")
                                        }
                                        mediaDao.updateFaceScanStatus(
                                            item.mediaStoreId,
                                            prefetched.skipStatus,
                                            activeModelVersion,
                                            item.dateModifiedSec
                                        )
                                        emptyList()
                                    }
                                    item.isVideo -> {
                                        faceEngine.processSingleMedia(
                                            media = item,
                                            speedMode = currentSettings.scanSpeedMode,
                                            recognizerProfile = currentSettings.recognizerProfile,
                                            enableFlipTta = currentSettings.enableFlipTta,
                                            skipClutter = skipClutter,
                                            includeVideos = includeVideos
                                        )
                                    }
                                    prefetched.rgbImage != null -> {
                                        faceEngine.processPrefetchedImage(
                                            media = item,
                                            rgbImage = prefetched.rgbImage,
                                            dHash = prefetched.dHash,
                                            decodeMs = prefetched.decodeMs,
                                            speedMode = currentSettings.scanSpeedMode,
                                            recognizerProfile = currentSettings.recognizerProfile,
                                            enableFlipTta = currentSettings.enableFlipTta,
                                            enableSmartZoom = currentSettings.enableSmartZoom,
                                            onExactDupCloned = { exactDupsClonedCount++ }
                                        )
                                    }
                                    else -> emptyList()
                                }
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
                            remainingCount = (remainingCount - 1).coerceAtLeast(0)
                            val nowMs = SystemClock.elapsedRealtime()
                            recentTimestampsMs.addLast(nowMs)
                            while (recentTimestampsMs.size > ETA_WINDOW_SIZE) {
                                recentTimestampsMs.removeFirst()
                            }
                            val pps = if (recentTimestampsMs.size >= 2) {
                                val spanSec = ((recentTimestampsMs.last() - recentTimestampsMs.first()) / 1000f).coerceAtLeast(0.25f)
                                (recentTimestampsMs.size - 1) / spanSec
                            } else {
                                val elapsedSec = ((nowMs - scanStartMs) / 1000f).coerceAtLeast(0.5f)
                                processedCount / elapsedSec
                            }
                            val eta = formatEta(remainingCount, pps)
                            // Thermal safety: full speed up to 45°C, stop scanning above 45°C
                            val overheat = checkOverheatStop(context)
                            _metrics.value = ScanMetrics(
                                photosPerSec = pps,
                                etaText = eta,
                                batteryTempC = overheat.batteryTempC,
                                skippedClutterCount = skippedClutterCount,
                                exactDupsClonedCount = exactDupsClonedCount,
                                scannedInSession = processedCount,
                                facesInSession = totalNewFaces
                            )

                            if (processedCount % 5 == 0 || remainingCount == 0) {
                                FaceScanForegroundService.renewWakeLockIfDue()
                                val totalInRun = processedCount + remainingCount
                                val pct = if (totalInRun > 0) (processedCount * 100) / totalInRun else 0
                                val notifText = if (eta != null) {
                                    "$processedCount / $totalInRun ($pct%) • $totalNewFaces faces • $eta"
                                } else {
                                    "$processedCount / $totalInRun ($pct%) • $totalNewFaces faces"
                                }
                                FaceScanForegroundService.updateNotification(
                                    context = context,
                                    text = notifText,
                                    processed = processedCount,
                                    total = totalInRun,
                                    indeterminate = false
                                )
                            }

                            if (overheat.shouldStop) {
                                val msg = overheat.message ?: "Stopped: battery exceeded 45°C."
                                Log.w(TAG, msg)
                                preferences.setLastScanError(msg)
                                _statusMessage.value = "Stopped (over 45°C)"
                                FaceScanForegroundService.postSummaryNotification(
                                    context = context,
                                    title = "Face scan stopped (over 45°C)",
                                    text = msg,
                                    showResumeAction = true
                                )
                                overheatStopped = true
                                prefetchChannel.cancel()
                                break
                            }
                        }
                    }

                    if (overheatStopped) break

                    // Skip costly per-batch incremental clustering during bulk scans (> 200 items);
                    // final reclusterAll() runs cleanly once at the end (Web parity).
                    if (batchNewFaces.isNotEmpty() && !bulkScanMode) {
                        faceEngine.clusteringManager.assignNewFacesIncremental(
                            newFaceIds = batchNewFaces,
                            strictness = currentSettings.strictness,
                            modelVersion = activeModelVersion
                        )
                    }
                }

                if (totalNewFaces > 0 && !overheatStopped) {
                    val finalSettings = preferences.settings.value
                    _statusMessage.value = "Grouping faces..."
                    FaceScanForegroundService.updateNotification(
                        context = context,
                        text = "Grouping detected faces...",
                        indeterminate = true
                    )
                    faceEngine.clusteringManager.reclusterAll(
                        strictness = finalSettings.strictness,
                        modelVersion = finalSettings.recognizerProfile.modelVersion
                    )
                }
                if (!overheatStopped) {
                    _statusMessage.value = null
                    FaceScanForegroundService.postSummaryNotification(
                        context = context,
                        title = "Face scan complete",
                        text = "Checked $processedCount items • found $totalNewFaces faces",
                        showResumeAction = false
                    )
                }
            } catch (ce: CancellationException) {
                _statusMessage.value = "Paused"
                throw ce
            } catch (t: Throwable) {
                val msg = "Scan failed: ${t.message ?: t.javaClass.simpleName}"
                Log.e(TAG, msg, t)
                preferences.setLastScanError(msg)
                FaceScanForegroundService.postSummaryNotification(
                    context = context,
                    title = "Face scan failed",
                    text = msg,
                    showResumeAction = true
                )
                _statusMessage.value = null
            } finally {
                if (activeScanGeneration == myGen) {
                    faceEngine.clusteringManager.clearIncrementalCache()
                    _isScanning.value = false
                    _metrics.value = ScanMetrics()
                    FaceScanForegroundService.stop(context)
                }
            }
        }
    }

    fun pauseScan() {
        activeScanGeneration++
        scanJob?.cancel()
        scanJob = null
        FaceIndexWorker.cancel(context)
        FaceScanForegroundService.stop(context)
        _isScanning.value = false
        _metrics.value = ScanMetrics()
        _statusMessage.value = "Paused"
    }

    /**
     * Web parity: re-runs only previously scanned 0-face photos using SCRFD-10G at scoreThreshold=0.38
     * (never rescans the whole library), then assigns any recovered faces incrementally.
     */
    fun retryZeroFaces(scoreThreshold: Float = 0.38f) {
        if (scanJob?.isActive == true) return
        val preRetryHeat = checkOverheatStop(context, bypassCache = true)
        if (preRetryHeat.shouldStop) {
            val msg = preRetryHeat.message ?: "Stopped: battery exceeded 45°C."
            Log.w(TAG, msg)
            preferences.setLastScanError(msg)
            _statusMessage.value = "Stopped (over 45°C)"
            return
        }
        val settings = preferences.settings.value
        val activeModelVersion = settings.recognizerProfile.modelVersion
        FaceIndexWorker.cancel(context)
        preferences.setLastScanError(null)
        _isScanning.value = true
        _metrics.value = ScanMetrics()
        _statusMessage.value = "Loading SCRFD-10G for 0-face retry..."
        FaceScanForegroundService.start(context, "Loading SCRFD-10G for 0-face retry...")

        scanJob = scope.launch {
            val myGen = ++activeScanGeneration
            val newFaceIds = ArrayList<Long>()
            try {
                val items = mediaDao.getNoFacesSnapshot(activeModelVersion)
                if (items.isEmpty()) {
                    _statusMessage.value = "No 0-face photos to retry"
                    return@launch
                }
                faceEngine.warmupModels(
                    speedMode = ScanSpeedMode.EXTREME,
                    recognizerProfile = settings.recognizerProfile,
                    enableFlipTta = settings.enableFlipTta
                )
                val startMs = SystemClock.elapsedRealtime()
                _statusMessage.value = "10G Retry (${items.size} photos)..."

                items.forEachIndexed { idx, item ->
                    try {
                        val ids = faceEngine.processSingleMedia(
                            media = item,
                            speedMode = ScanSpeedMode.EXTREME,
                            recognizerProfile = settings.recognizerProfile,
                            enableFlipTta = settings.enableFlipTta,
                            skipClutter = false,
                            includeVideos = false,
                            scoreThreshold = scoreThreshold,
                            skipExactDupCheck = true,
                            enableSmartZoom = true
                        )
                        newFaceIds.addAll(ids)
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (t: Throwable) {
                        Log.w(TAG, "10G retry skipped ${item.mediaStoreId}: ${t.message}")
                    }
                    val done = idx + 1
                    val elapsedSec = ((SystemClock.elapsedRealtime() - startMs) / 1000f).coerceAtLeast(0.5f)
                    val pps = done / elapsedSec
                    val eta = formatEta(items.size - done, pps)
                    _metrics.value = ScanMetrics(photosPerSec = pps, etaText = eta)
                    _statusMessage.value = "10G Retry $done/${items.size} (+${newFaceIds.size} faces)"
                    if (done % 5 == 0 || done == items.size) {
                        FaceScanForegroundService.updateNotification(
                            context,
                            "10G Retry $done/${items.size} • +${newFaceIds.size} faces"
                        )
                    }
                    val overheat = checkOverheatStop(context)
                    if (overheat.shouldStop) {
                        val msg = overheat.message ?: "Stopped: battery exceeded 45°C."
                        Log.w(TAG, msg)
                        preferences.setLastScanError(msg)
                        _statusMessage.value = "Stopped (over 45°C)"
                        return@launch
                    }
                }

                if (newFaceIds.isNotEmpty()) {
                    _statusMessage.value = "Grouping ${newFaceIds.size} recovered faces..."
                    faceEngine.clusteringManager.assignNewFacesIncremental(
                        newFaceIds = newFaceIds,
                        strictness = settings.strictness,
                        modelVersion = activeModelVersion
                    )
                }
                _statusMessage.value = "10G retry done (+${newFaceIds.size} faces)"
            } catch (ce: CancellationException) {
                _statusMessage.value = "Paused"
                throw ce
            } catch (t: Throwable) {
                val msg = "10G retry failed: ${t.message ?: t.javaClass.simpleName}"
                Log.e(TAG, msg, t)
                preferences.setLastScanError(msg)
                _statusMessage.value = null
            } finally {
                if (activeScanGeneration == myGen) {
                    faceEngine.clusteringManager.clearIncrementalCache()
                    _isScanning.value = false
                    _metrics.value = ScanMetrics()
                    FaceScanForegroundService.stop(context)
                }
            }
        }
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

    private data class PrefetchedMedia(
        val media: MediaEntity,
        val rgbImage: RgbImageBuffer? = null,
        val dHash: Long = 0L,
        val decodeMs: Long = 0L,
        val skipStatus: Int? = null,
        val isClutterSkip: Boolean = false
    )

    private companion object {
        const val TAG = "FaceScanCoordinator"
        const val BATCH_SIZE = 120
        const val PREFETCH_CAPACITY = 2
        const val ETA_WINDOW_SIZE = 30
        const val BULK_SCAN_THRESHOLD = 200
    }
}

internal const val MAX_SCAN_BATTERY_TEMP_C = 45.0f

internal data class ThermalStopCheck(
    val shouldStop: Boolean,
    val batteryTempC: Float?,
    val message: String? = null
)

@Volatile
private var lastThermalCheckMs: Long = 0L

@Volatile
private var cachedThermalStopCheck: ThermalStopCheck = ThermalStopCheck(shouldStop = false, batteryTempC = null)

internal fun readBatteryTempC(context: Context): Float? {
    val batIntent = try {
        context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    } catch (_: Throwable) {
        null
    }
    val rawTemp = batIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
    return if (rawTemp != Int.MIN_VALUE && rawTemp > 0) rawTemp / 10f else null
}

internal fun readOsThermalStatus(context: Context): Int {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return PowerManager.THERMAL_STATUS_NONE
    return context.getSystemService(PowerManager::class.java)?.currentThermalStatus
        ?: PowerManager.THERMAL_STATUS_NONE
}

internal fun checkOverheatStop(context: Context, bypassCache: Boolean = false): ThermalStopCheck {
    val nowMs = SystemClock.elapsedRealtime()
    if (!bypassCache && lastThermalCheckMs != 0L && nowMs - lastThermalCheckMs < 2_000L) {
        return cachedThermalStopCheck
    }
    lastThermalCheckMs = nowMs

    val batTempC = readBatteryTempC(context)
    // No throttling or pause at or below 45°C; stop scanning strictly above 45°C.
    // Ignores OEM thermal status when real battery temperature is available (e.g., Galaxy M14 5G stuck at SEVERE=3).
    val result = if (batTempC != null) {
        if (batTempC > MAX_SCAN_BATTERY_TEMP_C) {
            ThermalStopCheck(
                shouldStop = true,
                batteryTempC = batTempC,
                message = String.format(
                    Locale.US,
                    "Stopped: battery reached %.1f°C (limit 45°C). Let phone cool down, then tap Scan.",
                    batTempC
                )
            )
        } else {
            ThermalStopCheck(shouldStop = false, batteryTempC = batTempC)
        }
    } else {
        val thermalStatus = readOsThermalStatus(context)
        if (thermalStatus >= PowerManager.THERMAL_STATUS_CRITICAL) {
            ThermalStopCheck(
                shouldStop = true,
                batteryTempC = null,
                message = "Stopped: device reported critical temperature. Let phone cool down, then tap Scan."
            )
        } else {
            ThermalStopCheck(shouldStop = false, batteryTempC = null)
        }
    }
    cachedThermalStopCheck = result
    return result
}
