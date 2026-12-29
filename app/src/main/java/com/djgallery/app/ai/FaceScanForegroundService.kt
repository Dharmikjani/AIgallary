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
                // Satisfy Android 12–15 startForegroundService() contract even if STOP/PAUSE arrives before START completes
                if (!isServiceRunning) {
                    try {
                        ensureChannel()
                        val notif = buildNotification("Pausing scan...")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            startForeground(NOTIFICATION_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
                        } else {
                            startForeground(NOTIFICATION_ID, notif)
                        }
                    } catch (_: Throwable) {
                    }
                }
                app.faceScanCoordinator.pauseScan()
                releaseWakeLock()
                stopForeground(STOP_FOREGROUND_REMOVE)
                isServiceRunning = false
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_STOP -> {
                if (!isServiceRunning) {
                    try {
                        ensureChannel()
                        val notif = buildNotification("Stopping scan...")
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
                stopSelf()
                return START_NOT_STICKY
            }
            else -> {
                ensureChannel()
                val text = intent?.getStringExtra(EXTRA_TEXT) ?: "Scanning photos offline..."
                val notification = buildNotification(text)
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
                // Reference-counted=false: re-acquiring extends the 30-min timeout cleanly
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

    private fun buildNotification(text: String) = buildNotification(this, text)

    private fun ensureChannel() = ensureChannel(this)

    companion object {
        private const val CHANNEL_ID = "face_index_channel"
        private const val NOTIFICATION_ID = 4202
        private const val WAKE_LOCK_TAG = "DJGallery:FaceScanWakeLock"
        private const val MAX_WAKE_LOCK_MS = 30L * 60L * 1000L // 30-minute safety cap per acquire
        private const val WAKE_LOCK_RENEW_INTERVAL_MS = 10L * 60L * 1000L // renew every 10 min while active
        private const val ACTION_START = "com.djgallery.app.action.SCAN_START"
        private const val ACTION_PAUSE = "com.djgallery.app.action.SCAN_PAUSE"
        private const val ACTION_STOP = "com.djgallery.app.action.SCAN_STOP"
        private const val EXTRA_TEXT = "extra_text"

        @Volatile
        private var isServiceRunning: Boolean = false

        @Volatile
        private var activeInstance: FaceScanForegroundService? = null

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

        private fun buildNotification(context: Context, text: String) =
            NotificationCompat.Builder(context, CHANNEL_ID)
                .setSmallIcon(android.R.drawable.ic_menu_gallery)
                .setContentTitle("DJ Gallery — Offline People Scan")
                .setContentText(text)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(
                    PendingIntent.getActivity(
                        context,
                        0,
                        Intent(context, MainActivity::class.java),
                        PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
                    )
                )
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

        fun start(context: Context, text: String) {
            if (isServiceRunning) {
                updateNotification(context, text)
                return
            }
            try {
                val intent = Intent(context, FaceScanForegroundService::class.java)
                    .setAction(ACTION_START)
                    .putExtra(EXTRA_TEXT, text)
                ContextCompat.startForegroundService(context, intent)
            } catch (_: Throwable) {
                // App may still scan in-process if OS rejects FGS start
            }
        }

        fun updateNotification(context: Context, text: String) {
            // NEVER call startForegroundService() from updateNotification() — avoids Android 15
            // ForegroundServiceDidNotStartInTimeException when scan pauses/finishes quickly.
            if (!isServiceRunning) return
            try {
                ensureChannel(context)
                val manager = context.getSystemService(NotificationManager::class.java)
                manager?.notify(NOTIFICATION_ID, buildNotification(context, text))
            } catch (_: Throwable) {
            }
        }

        fun stop(context: Context) {
            isServiceRunning = false
            try {
                context.stopService(Intent(context, FaceScanForegroundService::class.java))
            } catch (_: Throwable) {
            }
        }
    }
}
