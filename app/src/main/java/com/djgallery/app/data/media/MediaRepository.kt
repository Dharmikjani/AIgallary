package com.djgallery.app.data.media

import android.app.PendingIntent
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import com.djgallery.app.ai.FaceEngine
import com.djgallery.app.data.local.AlbumSummaryRow
import com.djgallery.app.data.local.IndexProgressRow
import com.djgallery.app.data.local.MediaDao
import com.djgallery.app.data.local.MediaEntity
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.withContext

class MediaRepository(
    private val context: Context,
    private val mediaDao: MediaDao,
    private val scanner: MediaStoreScanner
) {
    fun observeAllActive(): Flow<List<MediaEntity>> = mediaDao.observeAllActive()
    fun observeFavorites(): Flow<List<MediaEntity>> = mediaDao.observeFavorites()
    fun observeVideos(): Flow<List<MediaEntity>> = mediaDao.observeVideos()
    fun observeTrashed(): Flow<List<MediaEntity>> = mediaDao.observeTrashed()
    fun observeByBucket(bucketId: Long): Flow<List<MediaEntity>> = mediaDao.observeByBucket(bucketId)
    fun observeAlbums(): Flow<List<AlbumSummaryRow>> = mediaDao.observeAlbums()
    fun observeFaceIndexProgress(modelVersion: Int, includeVideos: Boolean): Flow<IndexProgressRow> =
        mediaDao.observeFaceIndexProgress(modelVersion, includeVideos)
    fun observeMediaStoreChanges(): Flow<Unit> = scanner.observeMediaStoreChanges()

    suspend fun syncWithMediaStore() = withContext(Dispatchers.IO) {
        val freshItems = scanner.scanAllMedia()
        val existingById = mediaDao.getAllSnapshot().associateBy { it.mediaStoreId }

        val merged = freshItems.map { fresh ->
            val old = existingById[fresh.mediaStoreId]
            if (old == null) {
                fresh.copy(
                    faceScanStatus = MediaEntity.STATUS_PENDING
                )
            } else {
                val fileChanged = fresh.dateModifiedSec > old.scannedModifiedSec && old.scannedModifiedSec > 0L
                val preservedFavorite = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    fresh.isFavorite
                } else {
                    old.isFavorite
                }
                val preservedTrashed = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    fresh.isTrashed
                } else {
                    old.isTrashed
                }
                fresh.copy(
                    isFavorite = preservedFavorite,
                    isTrashed = preservedTrashed,
                    trashedAtMs = if (preservedTrashed) (old.trashedAtMs ?: System.currentTimeMillis()) else null,
                    faceScanStatus = when {
                        fileChanged -> MediaEntity.STATUS_PENDING
                        else -> old.faceScanStatus
                    },
                    faceScanModelVersion = if (fileChanged) 0 else old.faceScanModelVersion,
                    scannedModifiedSec = if (fileChanged) 0L else old.scannedModifiedSec,
                    dHash = if (fileChanged) null else old.dHash
                )
            }
        }

        if (merged.isNotEmpty()) {
            merged.chunked(400).forEach { chunk ->
                mediaDao.upsertAll(chunk)
            }
        }

        val freshIds = freshItems.asSequence().map { it.mediaStoreId }.toHashSet()
        val removedIds = existingById.keys.filter { it !in freshIds }
        if (removedIds.isNotEmpty()) {
            removedIds.chunked(400).forEach { chunk ->
                mediaDao.deleteByIds(chunk)
            }
        }
    }

    /**
     * On Android 11+ (API 30+), returns a system PendingIntent WITHOUT optimistically mutating
     * Room so canceling/denying the OS dialog never desyncs local favorite state.
     */
    suspend fun prepareFavoriteRequest(items: List<MediaEntity>, favorite: Boolean): PendingIntent? =
        withContext(Dispatchers.IO) {
            if (items.isEmpty()) return@withContext null
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                return@withContext try {
                    val uris = items.map { Uri.parse(it.contentUri) }
                    MediaStore.createFavoriteRequest(context.contentResolver, uris, favorite)
                } catch (_: Exception) {
                    null
                }
            }
            mediaDao.setFavorite(items.map { it.mediaStoreId }, favorite)
            null
        }

    suspend fun confirmFavoriteLocally(ids: List<Long>, favorite: Boolean) = withContext(Dispatchers.IO) {
        ids.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
            mediaDao.setFavorite(chunk, favorite)
        }
    }

    fun buildTrashIntent(items: List<MediaEntity>, trash: Boolean): PendingIntent? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && items.isNotEmpty()) {
            return try {
                val uris = items.map { Uri.parse(it.contentUri) }
                MediaStore.createTrashRequest(context.contentResolver, uris, trash)
            } catch (_: Exception) {
                null
            }
        }
        return null
    }

    fun buildPermanentDeleteIntent(items: List<MediaEntity>): PendingIntent? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && items.isNotEmpty()) {
            return try {
                val uris = items.map { Uri.parse(it.contentUri) }
                MediaStore.createDeleteRequest(context.contentResolver, uris)
            } catch (_: Exception) {
                null
            }
        }
        return null
    }

    suspend fun renameMediaFile(item: MediaEntity, newBaseName: String): Boolean = withContext(Dispatchers.IO) {
        try {
            val cleanBase = newBaseName.trim().replace(Regex("[\\\\/:*?\"<>|]"), "_")
            if (cleanBase.isEmpty()) return@withContext false
            val ext = item.displayName.substringAfterLast('.', "")
            val finalName = if (ext.isNotEmpty() && !cleanBase.endsWith(".$ext", ignoreCase = true)) {
                "$cleanBase.$ext"
            } else {
                cleanBase
            }
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, finalName)
            }
            val updated = context.contentResolver.update(Uri.parse(item.contentUri), values, null, null)
            updated > 0
        } catch (_: Exception) {
            false
        }
    }

    /**
     * Safely copies an image/video into an existing album's real relative path (when compatible
     * with Scoped Storage) or `Pictures/<albumName>` / `Movies/<albumName>` without modifying or
     * deleting the original file.
     */
    suspend fun copyMediaToAlbum(
        item: MediaEntity,
        albumName: String,
        targetRelativePath: String? = null
    ): Boolean = withContext(Dispatchers.IO) {
        try {
            val safeAlbum = albumName.trim().replace(Regex("[\\\\/:*?\"<>|]"), "_")
            if (safeAlbum.isEmpty()) return@withContext false
            val collection = if (item.isVideo) {
                MediaStore.Video.Media.EXTERNAL_CONTENT_URI
            } else {
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI
            }
            val rootDir = if (item.isVideo) Environment.DIRECTORY_MOVIES else Environment.DIRECTORY_PICTURES
            val cleanedTarget = targetRelativePath?.trim()?.trim('/')
            val relPath = if (!cleanedTarget.isNullOrBlank()) {
                val allowedForVideo = cleanedTarget.startsWith("${Environment.DIRECTORY_MOVIES}/") ||
                    cleanedTarget == Environment.DIRECTORY_MOVIES ||
                    cleanedTarget.startsWith("${Environment.DIRECTORY_DCIM}/") ||
                    cleanedTarget == Environment.DIRECTORY_DCIM
                val allowedForImage = cleanedTarget.startsWith("${Environment.DIRECTORY_PICTURES}/") ||
                    cleanedTarget == Environment.DIRECTORY_PICTURES ||
                    cleanedTarget.startsWith("${Environment.DIRECTORY_DCIM}/") ||
                    cleanedTarget == Environment.DIRECTORY_DCIM
                val allowed = if (item.isVideo) allowedForVideo else allowedForImage
                if (allowed) "$cleanedTarget/" else "$rootDir/$safeAlbum"
            } else {
                "$rootDir/$safeAlbum"
            }
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, item.displayName)
                put(MediaStore.MediaColumns.MIME_TYPE, item.mimeType)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.MediaColumns.RELATIVE_PATH, relPath)
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }
            }
            val destUri = context.contentResolver.insert(collection, values) ?: return@withContext false
            val copied = context.contentResolver.openInputStream(Uri.parse(item.contentUri))?.use { input ->
                context.contentResolver.openOutputStream(destUri)?.use { output ->
                    input.copyTo(output)
                    true
                } ?: false
            } ?: false

            if (!copied) {
                context.contentResolver.delete(destUri, null, null)
                return@withContext false
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val done = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
                context.contentResolver.update(destUri, done, null, null)
            }
            true
        } catch (_: Exception) {
            false
        }
    }

    suspend fun markLocalTrashed(ids: List<Long>, trashed: Boolean) = withContext(Dispatchers.IO) {
        val now = if (trashed) System.currentTimeMillis() else null
        ids.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
            mediaDao.setTrashed(chunk, trashed, now)
        }
    }

    suspend fun removeDeletedLocally(ids: List<Long>) = withContext(Dispatchers.IO) {
        ids.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
            mediaDao.deleteByIds(chunk)
        }
    }

    companion object {
        private const val SQL_CHUNK_SIZE = 450
        private val CLUTTER_TOKENS = listOf(
            "screenshot",
            "whatsapp",
            "telegram",
            "meme",
            "receipt",
            "document",
            "scan",
            "bill",
            "download",
            "snapchat",
            "status"
        )

        fun isClutterItem(item: MediaEntity): Boolean {
            val haystack = "${item.bucketName} ${item.relativePath} ${item.displayName}".lowercase()
            return CLUTTER_TOKENS.any { haystack.contains(it) }
        }
    }
}
