package com.djgallery.app.data.local

import androidx.room.Dao
import androidx.room.Query
import androidx.room.Upsert
import kotlinx.coroutines.flow.Flow

data class AlbumSummaryRow(
    val bucketId: Long,
    val bucketName: String,
    val itemCount: Int,
    val coverUri: String,
    val latestDateMs: Long
)

data class IndexProgressRow(
    val totalImages: Int,
    val scannedImages: Int,
    val pendingImages: Int,
    val errorImages: Int
)

@Dao
interface MediaDao {
    @Query(
        """
        SELECT * FROM media_items
        WHERE isTrashed = 0
        ORDER BY dateTakenMs DESC, mediaStoreId DESC
        """
    )
    fun observeAllActive(): Flow<List<MediaEntity>>

    @Query(
        """
        SELECT * FROM media_items
        WHERE isTrashed = 0 AND isFavorite = 1
        ORDER BY dateTakenMs DESC, mediaStoreId DESC
        """
    )
    fun observeFavorites(): Flow<List<MediaEntity>>

    @Query(
        """
        SELECT * FROM media_items
        WHERE isTrashed = 0 AND isVideo = 1
        ORDER BY dateTakenMs DESC, mediaStoreId DESC
        """
    )
    fun observeVideos(): Flow<List<MediaEntity>>

    @Query(
        """
        SELECT * FROM media_items
        WHERE isTrashed = 1
        ORDER BY trashedAtMs DESC, dateTakenMs DESC
        """
    )
    fun observeTrashed(): Flow<List<MediaEntity>>

    @Query(
        """
        SELECT m.* FROM media_items m
        WHERE m.isTrashed = 0 AND m.isVideo = 0 AND m.faceScanStatus = 1
          AND NOT EXISTS (
              SELECT 1 FROM faces f
              WHERE f.mediaStoreId = m.mediaStoreId AND f.isIgnored = 0 AND f.modelVersion = :modelVersion
          )
        ORDER BY m.dateTakenMs DESC, m.mediaStoreId DESC
        """
    )
    fun observeNoFaces(modelVersion: Int): Flow<List<MediaEntity>>

    @Query(
        """
        SELECT m.* FROM media_items m
        WHERE m.isTrashed = 0 AND m.isVideo = 0 AND m.faceScanStatus = 1
          AND NOT EXISTS (
              SELECT 1 FROM faces f
              WHERE f.mediaStoreId = m.mediaStoreId AND f.isIgnored = 0 AND f.modelVersion = :modelVersion
          )
        ORDER BY m.dateTakenMs DESC, m.mediaStoreId DESC
        """
    )
    suspend fun getNoFacesSnapshot(modelVersion: Int): List<MediaEntity>

    @Query(
        """
        SELECT * FROM media_items
        WHERE isTrashed = 0 AND bucketId = :bucketId
        ORDER BY dateTakenMs DESC, mediaStoreId DESC
        """
    )
    fun observeByBucket(bucketId: Long): Flow<List<MediaEntity>>

    @Query(
        """
        SELECT
            bucketId,
            bucketName,
            COUNT(*) AS itemCount,
            (SELECT m2.contentUri FROM media_items m2
             WHERE m2.bucketId = media_items.bucketId AND m2.isTrashed = 0
             ORDER BY m2.dateTakenMs DESC, m2.mediaStoreId DESC LIMIT 1) AS coverUri,
            MAX(dateTakenMs) AS latestDateMs
        FROM media_items
        WHERE isTrashed = 0
        GROUP BY bucketId
        ORDER BY latestDateMs DESC
        """
    )
    fun observeAlbums(): Flow<List<AlbumSummaryRow>>

    @Query(
        """
        SELECT
            COUNT(*) AS totalImages,
            SUM(CASE WHEN faceScanStatus = 1 AND faceScanModelVersion = :modelVersion THEN 1 ELSE 0 END) AS scannedImages,
            SUM(CASE WHEN faceScanStatus = 0 OR (faceScanStatus IN (1, 2) AND faceScanModelVersion != :modelVersion) THEN 1 ELSE 0 END) AS pendingImages,
            SUM(CASE WHEN faceScanStatus = 3 AND faceScanModelVersion = :modelVersion THEN 1 ELSE 0 END) AS errorImages
        FROM media_items
        WHERE isTrashed = 0 AND (:includeVideos = 1 OR isVideo = 0)
        """
    )
    fun observeFaceIndexProgress(modelVersion: Int, includeVideos: Boolean): Flow<IndexProgressRow>

    @Query("SELECT * FROM media_items WHERE mediaStoreId = :id LIMIT 1")
    suspend fun getById(id: Long): MediaEntity?

    @Query("SELECT * FROM media_items")
    suspend fun getAllSnapshot(): List<MediaEntity>

    @Query(
        """
        SELECT * FROM media_items
        WHERE isTrashed = 0 AND (:includeVideos = 1 OR isVideo = 0)
          AND (faceScanStatus = 0 OR (faceScanStatus IN (1, 2) AND faceScanModelVersion != :modelVersion))
        ORDER BY dateTakenMs DESC
        LIMIT :limit
        """
    )
    suspend fun getPendingForFaceScan(modelVersion: Int, includeVideos: Boolean, limit: Int): List<MediaEntity>

    @Upsert
    suspend fun upsertAll(items: List<MediaEntity>)

    @Query("DELETE FROM media_items WHERE mediaStoreId IN (:ids)")
    suspend fun deleteByIds(ids: List<Long>)

    @Query("UPDATE media_items SET isFavorite = :favorite WHERE mediaStoreId IN (:ids)")
    suspend fun setFavorite(ids: List<Long>, favorite: Boolean)

    @Query("UPDATE media_items SET isTrashed = :trashed, trashedAtMs = :trashedAtMs WHERE mediaStoreId IN (:ids)")
    suspend fun setTrashed(ids: List<Long>, trashed: Boolean, trashedAtMs: Long?)

    @Query(
        """
        UPDATE media_items
        SET faceScanStatus = :status, faceScanModelVersion = :modelVersion, scannedModifiedSec = :modifiedSec
        WHERE mediaStoreId = :mediaStoreId
        """
    )
    suspend fun updateFaceScanStatus(
        mediaStoreId: Long,
        status: Int,
        modelVersion: Int,
        modifiedSec: Long
    )

    @Query(
        """
        SELECT COUNT(*) FROM media_items
        WHERE isTrashed = 0 AND (:includeVideos = 1 OR isVideo = 0)
          AND (faceScanStatus = 0 OR (faceScanStatus IN (1, 2) AND faceScanModelVersion != :modelVersion))
        """
    )
    suspend fun countPendingImages(modelVersion: Int, includeVideos: Boolean): Int

    @Query("UPDATE media_items SET dHash = :dHash WHERE mediaStoreId = :mediaStoreId")
    suspend fun updateDHash(mediaStoreId: Long, dHash: Long)

    @Query(
        """
        SELECT * FROM media_items
        WHERE faceScanStatus = 1
          AND faceScanModelVersion = :modelVersion
          AND isVideo = 0
          AND dHash = :dHash
          AND sizeBytes = :sizeBytes
          AND mediaStoreId != :excludeMediaStoreId
        LIMIT 1
        """
    )
    suspend fun findExactDuplicateScanned(
        dHash: Long,
        sizeBytes: Long,
        modelVersion: Int,
        excludeMediaStoreId: Long
    ): MediaEntity?

    @Query("UPDATE media_items SET faceScanStatus = 0, faceScanModelVersion = 0 WHERE isTrashed = 0")
    suspend fun resetAllFaceScans()

    @Query("UPDATE media_items SET faceScanStatus = 0 WHERE isTrashed = 0 AND faceScanStatus = 2 AND isVideo = 1")
    suspend fun resetSkippedVideos()

    @Query("UPDATE media_items SET faceScanStatus = 0 WHERE isTrashed = 0 AND faceScanStatus = 2 AND isVideo = 0")
    suspend fun resetSkippedClutter()
}
