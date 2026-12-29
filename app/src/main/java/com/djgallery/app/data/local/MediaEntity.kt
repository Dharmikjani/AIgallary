package com.djgallery.app.data.local

import androidx.room.Entity
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(
    tableName = "media_items",
    indices = [
        Index(value = ["dateTakenMs"]),
        Index(value = ["bucketId"]),
        Index(value = ["faceScanStatus"]),
        Index(value = ["isTrashed", "dateTakenMs"]),
        Index(value = ["dHash", "sizeBytes"], name = "index_media_items_dHash_sizeBytes")
    ]
)
data class MediaEntity(
    @PrimaryKey
    val mediaStoreId: Long,
    val contentUri: String,
    val displayName: String,
    val bucketId: Long,
    val bucketName: String,
    val relativePath: String,
    val mimeType: String,
    val isVideo: Boolean,
    val durationMs: Long,
    val width: Int,
    val height: Int,
    val sizeBytes: Long,
    val dateTakenMs: Long,
    val dateModifiedSec: Long,
    val isFavorite: Boolean = false,
    val isTrashed: Boolean = false,
    val trashedAtMs: Long? = null,
    val faceScanStatus: Int = STATUS_PENDING,
    val faceScanModelVersion: Int = 0,
    val scannedModifiedSec: Long = 0L,
    val dHash: Long? = null
) {
    companion object {
        const val STATUS_PENDING = 0
        const val STATUS_SCANNED = 1
        const val STATUS_SKIPPED = 2
        const val STATUS_ERROR = 3
    }
}
