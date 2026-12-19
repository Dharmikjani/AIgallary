package com.djgallery.app.data.media

import android.content.ContentResolver
import android.content.ContentUris
import android.content.Context
import android.database.ContentObserver
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import com.djgallery.app.data.local.MediaEntity
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow

class MediaStoreScanner(private val context: Context) {

    fun observeMediaStoreChanges(): Flow<Unit> = callbackFlow {
        val observer = object : ContentObserver(Handler(Looper.getMainLooper())) {
            override fun onChange(selfChange: Boolean) {
                trySend(Unit)
            }
        }
        val resolver = context.contentResolver
        resolver.registerContentObserver(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, true, observer)
        resolver.registerContentObserver(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, true, observer)
        awaitClose {
            resolver.unregisterContentObserver(observer)
        }
    }

    fun scanAllMedia(): List<MediaEntity> {
        val results = ArrayList<MediaEntity>(512)
        results.addAll(queryCollection(isVideo = false, includeTrashedOnly = false))
        results.addAll(queryCollection(isVideo = true, includeTrashedOnly = false))
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            results.addAll(queryCollection(isVideo = false, includeTrashedOnly = true))
            results.addAll(queryCollection(isVideo = true, includeTrashedOnly = true))
        }
        return results
    }

    private fun queryCollection(isVideo: Boolean, includeTrashedOnly: Boolean): List<MediaEntity> {
        val collectionUri: Uri = if (isVideo) {
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI
        } else {
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        }

        val projection = buildList {
            add(MediaStore.MediaColumns._ID)
            add(MediaStore.MediaColumns.DISPLAY_NAME)
            add(MediaStore.MediaColumns.BUCKET_ID)
            add(MediaStore.MediaColumns.BUCKET_DISPLAY_NAME)
            add(MediaStore.MediaColumns.MIME_TYPE)
            add(MediaStore.MediaColumns.WIDTH)
            add(MediaStore.MediaColumns.HEIGHT)
            add(MediaStore.MediaColumns.SIZE)
            add(MediaStore.MediaColumns.DATE_TAKEN)
            add(MediaStore.MediaColumns.DATE_ADDED)
            add(MediaStore.MediaColumns.DATE_MODIFIED)
            if (isVideo) {
                add(MediaStore.Video.VideoColumns.DURATION)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                add(MediaStore.MediaColumns.RELATIVE_PATH)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                add(MediaStore.MediaColumns.IS_FAVORITE)
                add(MediaStore.MediaColumns.IS_TRASHED)
            }
        }.toTypedArray()

        val cursor = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val queryArgs = Bundle().apply {
                putStringArray(
                    ContentResolver.QUERY_ARG_SORT_COLUMNS,
                    arrayOf(MediaStore.MediaColumns.DATE_TAKEN, MediaStore.MediaColumns.DATE_ADDED)
                )
                putInt(ContentResolver.QUERY_ARG_SORT_DIRECTION, ContentResolver.QUERY_SORT_DIRECTION_DESCENDING)
                if (includeTrashedOnly) {
                    putInt(MediaStore.QUERY_ARG_MATCH_TRASHED, MediaStore.MATCH_ONLY)
                }
            }
            context.contentResolver.query(collectionUri, projection, queryArgs, null)
        } else {
            val sortOrder = "${MediaStore.MediaColumns.DATE_TAKEN} DESC, ${MediaStore.MediaColumns.DATE_ADDED} DESC"
            context.contentResolver.query(collectionUri, projection, null, null, sortOrder)
        }

        val items = ArrayList<MediaEntity>()
        cursor?.use { c ->
            val idIdx = c.getColumnIndexOrThrow(MediaStore.MediaColumns._ID)
            val nameIdx = c.getColumnIndex(MediaStore.MediaColumns.DISPLAY_NAME)
            val bucketIdIdx = c.getColumnIndex(MediaStore.MediaColumns.BUCKET_ID)
            val bucketNameIdx = c.getColumnIndex(MediaStore.MediaColumns.BUCKET_DISPLAY_NAME)
            val mimeIdx = c.getColumnIndex(MediaStore.MediaColumns.MIME_TYPE)
            val widthIdx = c.getColumnIndex(MediaStore.MediaColumns.WIDTH)
            val heightIdx = c.getColumnIndex(MediaStore.MediaColumns.HEIGHT)
            val sizeIdx = c.getColumnIndex(MediaStore.MediaColumns.SIZE)
            val dateTakenIdx = c.getColumnIndex(MediaStore.MediaColumns.DATE_TAKEN)
            val dateAddedIdx = c.getColumnIndex(MediaStore.MediaColumns.DATE_ADDED)
            val dateModifiedIdx = c.getColumnIndex(MediaStore.MediaColumns.DATE_MODIFIED)
            val durationIdx = if (isVideo) c.getColumnIndex(MediaStore.Video.VideoColumns.DURATION) else -1
            val relPathIdx = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                c.getColumnIndex(MediaStore.MediaColumns.RELATIVE_PATH)
            } else -1
            val favIdx = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                c.getColumnIndex(MediaStore.MediaColumns.IS_FAVORITE)
            } else -1
            val trashedIdx = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                c.getColumnIndex(MediaStore.MediaColumns.IS_TRASHED)
            } else -1

            while (c.moveToNext()) {
                val id = c.getLong(idIdx)
                val contentUri = ContentUris.withAppendedId(collectionUri, id).toString()
                val sizeBytes = if (sizeIdx >= 0) c.getLong(sizeIdx) else 0L
                if (sizeBytes <= 0L) continue

                val dateTakenRaw = if (dateTakenIdx >= 0) c.getLong(dateTakenIdx) else 0L
                val dateAddedSec = if (dateAddedIdx >= 0) c.getLong(dateAddedIdx) else 0L
                val dateModifiedSec = if (dateModifiedIdx >= 0) c.getLong(dateModifiedIdx) else 0L
                val normalizedDateMs = when {
                    dateTakenRaw > 0L -> dateTakenRaw
                    dateModifiedSec > 0L -> dateModifiedSec * 1000L
                    dateAddedSec > 0L -> dateAddedSec * 1000L
                    else -> System.currentTimeMillis()
                }

                val isFav = favIdx >= 0 && c.getInt(favIdx) == 1
                val isTrashed = trashedIdx >= 0 && c.getInt(trashedIdx) == 1
                val bucketName = (if (bucketNameIdx >= 0) c.getString(bucketNameIdx) else null)
                    ?.takeIf { it.isNotBlank() } ?: "Phone Storage"

                items.add(
                    MediaEntity(
                        mediaStoreId = id,
                        contentUri = contentUri,
                        displayName = (if (nameIdx >= 0) c.getString(nameIdx) else null) ?: "media_$id",
                        bucketId = if (bucketIdIdx >= 0) c.getLong(bucketIdIdx) else 0L,
                        bucketName = bucketName,
                        relativePath = (if (relPathIdx >= 0) c.getString(relPathIdx) else null).orEmpty(),
                        mimeType = (if (mimeIdx >= 0) c.getString(mimeIdx) else null)
                            ?: if (isVideo) "video/mp4" else "image/jpeg",
                        isVideo = isVideo,
                        durationMs = if (durationIdx >= 0) c.getLong(durationIdx) else 0L,
                        width = if (widthIdx >= 0) c.getInt(widthIdx) else 0,
                        height = if (heightIdx >= 0) c.getInt(heightIdx) else 0,
                        sizeBytes = sizeBytes,
                        dateTakenMs = normalizedDateMs,
                        dateModifiedSec = dateModifiedSec,
                        isFavorite = isFav,
                        isTrashed = isTrashed,
                        trashedAtMs = if (isTrashed) System.currentTimeMillis() else null
                    )
                )
            }
        }
        return items
    }
}
