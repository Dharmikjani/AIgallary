package com.djgallery.app.ai

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.djgallery.app.DJGalleryApplication
import com.djgallery.app.MainActivity

/**
 * Keeps offline face indexing alive on Galaxy M14 5G when the app is minimized or screen turns off,
 * using a foreground dataSync service + scoped PARTIAL_WAKE_LOCK, and handing off cleanly to
 * [FaceIndexWorker] if Android 15 enforces a foreground service timeout.
 */
class FaceScanForegroundService : Service() {

    private var wakeLock: PowerManager.WakeLock? = null
    @Volatile
    private var lastWakeLockRenewMs: Long = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val app = applicationContext as DJGalleryApplication
        when (intent?.action) {
            ACTION_PAUSE -> {
                if (!isServiceRunning) {
                    try {
                        ensureChannel()
                        val notif = buildProgressNotification("Pausing scan...", 0, 0, true)
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            startForeground(NOTIFICATION_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
                        } else {
                            startForeground(NOTIFICATION_ID, notif)
                        }
                    } catch (_: Throwable) {
                    }
                }
                app.faceScanCoordinator.pauseScan()
                postSummaryNotification(
                    context = this,
                    title = "Face scan paused",
                    text = "Tap Resume to continue scanning offline.",
                    showResumeAction = true
                )
                releaseWakeLock()
                stopForeground(STOP_FOREGROUND_REMOVE)
                isServiceRunning = false
                activeInstance = null
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_RESUME -> {
                ensureChannel()
                cancelSummaryNotification(this)
                val notif = buildProgressNotification("Resuming face scan...", 0, 0, true)
                try {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        startForeground(NOTIFICATION_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
                    } else {
                        startForeground(NOTIFICATION_ID, notif)
                    }
                    isServiceRunning = true
                    activeInstance = this
                    acquireWakeLockIfNeeded()
                    app.faceScanCoordinator.startScan(forceImmediate = true)
                } catch (_: Throwable) {
                    isServiceRunning = false
                    activeInstance = null
                    releaseWakeLock()
                    stopSelf()
                }
                return START_NOT_STICKY
            }
            ACTION_STOP -> {
                if (!isServiceRunning) {
                    try {
                        ensureChannel()
                        val notif = buildProgressNotification("Stopping scan...", 0, 0, true)
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            startForeground(NOTIFICATION_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
                        } else {
                            startForeground(NOTIFICATION_ID, notif)
                        }
                    } catch (_: Throwable) {
                    }
                }
                releaseWakeLock()
                stopForeground(STOP_FOREGROUND_REMOVE)
                isServiceRunning = false
                activeInstance = null
                stopSelf()
                return START_NOT_STICKY
            }
            else -> {
                ensureChannel()
                cancelSummaryNotification(this)
                val text = pendingProgressText ?: intent?.getStringExtra(EXTRA_TEXT) ?: "Scanning photos offline..."
                val notification = buildProgressNotification(
                    text = text,
                    processed = pendingProcessed,
                    total = pendingTotal,
                    indeterminate = pendingIndeterminate
                )
                try {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        startForeground(
                            NOTIFICATION_ID,
                            notification,
                            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                        )
                    } else {
                        startForeground(NOTIFICATION_ID, notification)
                    }
                    isServiceRunning = true
                    activeInstance = this
                    acquireWakeLockIfNeeded()
                } catch (_: Throwable) {
                    isServiceRunning = false
                    activeInstance = null
                    releaseWakeLock()
                    stopSelf()
                }
                return START_NOT_STICKY
            }
        }
    }

    override fun onTimeout(startId: Int) {
        val app = applicationContext as DJGalleryApplication
        app.faceScanCoordinator.pauseScan()
        FaceIndexWorker.enqueue(
            context = applicationContext,
            requireCharging = app.preferences.settings.value.requireCharging,
            replaceExisting = false
        )
        postSummaryNotification(
            context = applicationContext,
            title = "Scan moved to background",
            text = "Continuing offline face indexing via WorkManager.",
            showResumeAction = false
        )
        releaseWakeLock()
        stopSelf()
    }

    override fun onDestroy() {
        isServiceRunning = false
        if (activeInstance === this) activeInstance = null
        releaseWakeLock()
        super.onDestroy()
    }

    private fun acquireWakeLockIfNeeded() {
        val now = SystemClock.elapsedRealtime()
        val wl = wakeLock ?: (getSystemService(PowerManager::class.java)
            ?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG)
            ?.apply { setReferenceCounted(false) }
            ?.also { wakeLock = it }) ?: return
        if (!wl.isHeld || (now - lastWakeLockRenewMs) >= WAKE_LOCK_RENEW_INTERVAL_MS) {
            try {
                wl.acquire(MAX_WAKE_LOCK_MS)
                lastWakeLockRenewMs = now
            } catch (_: Throwable) {
            }
        }
    }

    private fun releaseWakeLock() {
        try {
            if (wakeLock?.isHeld == true) {
                wakeLock?.release()
            }
        } catch (_: Throwable) {
        } finally {
            wakeLock = null
        }
    }

    private fun buildProgressNotification(
        text: String,
        processed: Int,
        total: Int,
        indeterminate: Boolean
    ) = buildNotification(this, text, processed, total, indeterminate)

    private fun ensureChannel() = ensureChannel(this)

    companion object {
        const val EXTRA_OPEN_TAB = "extra_open_tab"
        private const val CHANNEL_ID = "face_index_channel"
        private const val NOTIFICATION_ID = 4202
        private const val SUMMARY_NOTIFICATION_ID = 4203
        private const val WAKE_LOCK_TAG = "DJGallery:FaceScanWakeLock"
        private const val MAX_WAKE_LOCK_MS = 30L * 60L * 1000L
        private const val WAKE_LOCK_RENEW_INTERVAL_MS = 10L * 60L * 1000L
        private const val ACTION_START = "com.djgallery.app.action.SCAN_START"
        private const val ACTION_PAUSE = "com.djgallery.app.action.SCAN_PAUSE"
        private const val ACTION_RESUME = "com.djgallery.app.action.SCAN_RESUME"
        private const val ACTION_STOP = "com.djgallery.app.action.SCAN_STOP"
        private const val EXTRA_TEXT = "extra_text"

        @Volatile
        private var isServiceRunning: Boolean = false

        @Volatile
        private var activeInstance: FaceScanForegroundService? = null

        @Volatile
        private var pendingProgressText: String? = null

        @Volatile
        private var pendingProcessed: Int = 0

        @Volatile
        private var pendingTotal: Int = 0

        @Volatile
        private var pendingIndeterminate: Boolean = true

        fun renewWakeLockIfDue() {
            if (!isServiceRunning) return
            activeInstance?.acquireWakeLockIfNeeded()
        }

        private fun ensureChannel(context: Context) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                val manager = context.getSystemService(NotificationManager::class.java)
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

        private fun openPeoplePendingIntent(context: Context): PendingIntent {
            val openIntent = Intent(context, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
                putExtra(EXTRA_OPEN_TAB, "PEOPLE")
            }
            return PendingIntent.getActivity(
                context,
                0,
                openIntent,
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
            )
        }

        private fun buildNotification(
            context: Context,
            text: String,
            processed: Int = 0,
            total: Int = 0,
            indeterminate: Boolean = true
        ) = NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_gallery)
            .setContentTitle("Scanning faces offline")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(NotificationCompat.CATEGORY_PROGRESS)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setProgress(total.coerceAtLeast(0), processed.coerceIn(0, total.coerceAtLeast(0)), indeterminate || total <= 0)
            .setContentIntent(openPeoplePendingIntent(context))
            .addAction(
                android.R.drawable.ic_media_pause,
                "Pause",
                PendingIntent.getService(
                    context,
                    1,
                    Intent(context, FaceScanForegroundService::class.java).setAction(ACTION_PAUSE),
                    PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
                )
            )
            .build()

        fun postSummaryNotification(
            context: Context,
            title: String,
            text: String,
            showResumeAction: Boolean = false
        ) {
            try {
                ensureChannel(context)
                val builder = NotificationCompat.Builder(context, CHANNEL_ID)
                    .setSmallIcon(android.R.drawable.ic_menu_gallery)
                    .setContentTitle(title)
                    .setContentText(text)
                    .setAutoCancel(true)
                    .setOnlyAlertOnce(true)
                    .setContentIntent(openPeoplePendingIntent(context))
                if (showResumeAction) {
                    builder.addAction(
                        android.R.drawable.ic_media_play,
                        "Resume",
                        PendingIntent.getService(
                            context,
                            2,
                            Intent(context, FaceScanForegroundService::class.java).setAction(ACTION_RESUME),
                            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
                        )
                    )
                }
                context.getSystemService(NotificationManager::class.java)
                    ?.notify(SUMMARY_NOTIFICATION_ID, builder.build())
            } catch (_: Throwable) {
            }
        }

        fun cancelSummaryNotification(context: Context) {
            try {
                context.getSystemService(NotificationManager::class.java)
                    ?.cancel(SUMMARY_NOTIFICATION_ID)
            } catch (_: Throwable) {
            }
        }

        fun start(context: Context, text: String) {
            pendingProgressText = text
            pendingProcessed = 0
            pendingTotal = 0
            pendingIndeterminate = true
            cancelSummaryNotification(context)
            if (isServiceRunning) {
                updateNotification(context, text, 0, 0, true)
                return
            }
            try {
                val intent = Intent(context, FaceScanForegroundService::class.java)
                    .setAction(ACTION_START)
                    .putExtra(EXTRA_TEXT, text)
                ContextCompat.startForegroundService(context, intent)
            } catch (_: Throwable) {
            }
        }

        fun updateNotification(
            context: Context,
            text: String,
            processed: Int = 0,
            total: Int = 0,
            indeterminate: Boolean = total <= 0
        ) {
            pendingProgressText = text
            pendingProcessed = processed
            pendingTotal = total
            pendingIndeterminate = indeterminate
            if (!isServiceRunning) return
            try {
                ensureChannel(context)
                val manager = context.getSystemService(NotificationManager::class.java)
                manager?.notify(
                    NOTIFICATION_ID,
                    buildNotification(context, text, processed, total, indeterminate)
                )
            } catch (_: Throwable) {
            }
        }

        fun stop(context: Context) {
            isServiceRunning = false
            pendingProgressText = null
            try {
                context.stopService(Intent(context, FaceScanForegroundService::class.java))
            } catch (_: Throwable) {
            }
        }
    }
}
