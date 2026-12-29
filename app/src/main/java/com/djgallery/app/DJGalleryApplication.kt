package com.djgallery.app

import android.app.Application
import android.os.Build
import androidx.room.withTransaction
import coil.ImageLoader
import coil.ImageLoaderFactory
import coil.decode.GifDecoder
import coil.decode.ImageDecoderDecoder
import coil.decode.VideoFrameDecoder
import coil.disk.DiskCache
import coil.memory.MemoryCache
import com.djgallery.app.ai.FaceClusteringManager
import com.djgallery.app.ai.FaceEngine
import com.djgallery.app.ai.FaceScanCoordinator
import com.djgallery.app.data.local.GalleryDatabase
import com.djgallery.app.data.media.MediaRepository
import com.djgallery.app.data.media.MediaStoreScanner
import com.djgallery.app.data.prefs.AppPreferences

class DJGalleryApplication : Application(), ImageLoaderFactory {

    val database: GalleryDatabase by lazy { GalleryDatabase.getInstance(this) }
    val preferences: AppPreferences by lazy { AppPreferences(this) }

    val mediaRepository: MediaRepository by lazy {
        MediaRepository(
            context = this,
            mediaDao = database.mediaDao(),
            scanner = MediaStoreScanner(this)
        )
    }

    val clusteringManager: FaceClusteringManager by lazy {
        FaceClusteringManager(
            faceDao = database.faceDao(),
            personDao = database.personDao(),
            mediaDao = database.mediaDao()
        )
    }

    val faceEngine: FaceEngine by lazy {
        FaceEngine(
            context = this,
            mediaDao = database.mediaDao(),
            faceDao = database.faceDao(),
            personDao = database.personDao(),
            clusteringManager = clusteringManager,
            withDbTransaction = { block -> database.withTransaction { block() } }
        )
    }

    val faceScanCoordinator: FaceScanCoordinator by lazy {
        FaceScanCoordinator(
            context = this,
            mediaDao = database.mediaDao(),
            faceEngine = faceEngine,
            preferences = preferences
        )
    }

    override fun newImageLoader(): ImageLoader {
        // Memory cache tuned for 6 GB RAM Galaxy M14 5G with fast 90Hz grid scrolling
        return ImageLoader.Builder(this)
            .components {
                add(VideoFrameDecoder.Factory())
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    add(ImageDecoderDecoder.Factory())
                } else {
                    add(GifDecoder.Factory())
                }
            }
            .memoryCache {
                MemoryCache.Builder(this)
                    .maxSizePercent(0.18)
                    .build()
            }
            .diskCache {
                DiskCache.Builder()
                    .directory(cacheDir.resolve("image_cache"))
                    .maxSizeBytes(128L * 1024L * 1024L)
                    .build()
            }
            .crossfade(false)
            .build()
    }
}
