package com.djgallery.app.data.local

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

data class PersonSummaryRow(
    val personId: Long,
    val name: String?,
    val isHidden: Boolean,
    val isPinned: Boolean,
    val photoCount: Int,
    val coverUri: String?,
    val coverLeftNorm: Float?,
    val coverTopNorm: Float?,
    val coverRightNorm: Float?,
    val coverBottomNorm: Float?,
    val latestDateMs: Long
)

@Dao
interface PersonDao {
    @Query(
        """
        SELECT
            p.personId,
            p.name,
            p.isHidden,
            p.isPinned,
            COUNT(DISTINCT m.mediaStoreId) AS photoCount,
            COALESCE(
                (SELECT mCover.contentUri FROM faces fCover
                 INNER JOIN media_items mCover ON mCover.mediaStoreId = fCover.mediaStoreId
                 WHERE fCover.faceId = p.coverFaceId AND fCover.personId = p.personId AND fCover.isIgnored = 0 AND fCover.modelVersion = :modelVersion AND mCover.isTrashed = 0 LIMIT 1),
                (SELECT mBest.contentUri FROM faces fBest
                 INNER JOIN media_items mBest ON mBest.mediaStoreId = fBest.mediaStoreId
                 WHERE fBest.personId = p.personId AND fBest.isIgnored = 0 AND fBest.modelVersion = :modelVersion AND mBest.isTrashed = 0
                 ORDER BY fBest.qualityScore DESC, mBest.dateTakenMs DESC LIMIT 1)
            ) AS coverUri,
            COALESCE(
                (SELECT fCover.leftNorm FROM faces fCover
                 INNER JOIN media_items mCover ON mCover.mediaStoreId = fCover.mediaStoreId
                 WHERE fCover.faceId = p.coverFaceId AND fCover.personId = p.personId AND fCover.isIgnored = 0 AND fCover.modelVersion = :modelVersion AND mCover.isTrashed = 0 LIMIT 1),
                (SELECT fBest.leftNorm FROM faces fBest
                 INNER JOIN media_items mBest ON mBest.mediaStoreId = fBest.mediaStoreId
                 WHERE fBest.personId = p.personId AND fBest.isIgnored = 0 AND fBest.modelVersion = :modelVersion AND mBest.isTrashed = 0
                 ORDER BY fBest.qualityScore DESC, mBest.dateTakenMs DESC LIMIT 1)
            ) AS coverLeftNorm,
            COALESCE(
                (SELECT fCover.topNorm FROM faces fCover
                 INNER JOIN media_items mCover ON mCover.mediaStoreId = fCover.mediaStoreId
                 WHERE fCover.faceId = p.coverFaceId AND fCover.personId = p.personId AND fCover.isIgnored = 0 AND fCover.modelVersion = :modelVersion AND mCover.isTrashed = 0 LIMIT 1),
                (SELECT fBest.topNorm FROM faces fBest
                 INNER JOIN media_items mBest ON mBest.mediaStoreId = fBest.mediaStoreId
                 WHERE fBest.personId = p.personId AND fBest.isIgnored = 0 AND fBest.modelVersion = :modelVersion AND mBest.isTrashed = 0
                 ORDER BY fBest.qualityScore DESC, mBest.dateTakenMs DESC LIMIT 1)
            ) AS coverTopNorm,
            COALESCE(
                (SELECT fCover.rightNorm FROM faces fCover
                 INNER JOIN media_items mCover ON mCover.mediaStoreId = fCover.mediaStoreId
                 WHERE fCover.faceId = p.coverFaceId AND fCover.personId = p.personId AND fCover.isIgnored = 0 AND fCover.modelVersion = :modelVersion AND mCover.isTrashed = 0 LIMIT 1),
                (SELECT fBest.rightNorm FROM faces fBest
                 INNER JOIN media_items mBest ON mBest.mediaStoreId = fBest.mediaStoreId
                 WHERE fBest.personId = p.personId AND fBest.isIgnored = 0 AND fBest.modelVersion = :modelVersion AND mBest.isTrashed = 0
                 ORDER BY fBest.qualityScore DESC, mBest.dateTakenMs DESC LIMIT 1)
            ) AS coverRightNorm,
            COALESCE(
                (SELECT fCover.bottomNorm FROM faces fCover
                 INNER JOIN media_items mCover ON mCover.mediaStoreId = fCover.mediaStoreId
                 WHERE fCover.faceId = p.coverFaceId AND fCover.personId = p.personId AND fCover.isIgnored = 0 AND fCover.modelVersion = :modelVersion AND mCover.isTrashed = 0 LIMIT 1),
                (SELECT fBest.bottomNorm FROM faces fBest
                 INNER JOIN media_items mBest ON mBest.mediaStoreId = fBest.mediaStoreId
                 WHERE fBest.personId = p.personId AND fBest.isIgnored = 0 AND fBest.modelVersion = :modelVersion AND mBest.isTrashed = 0
                 ORDER BY fBest.qualityScore DESC, mBest.dateTakenMs DESC LIMIT 1)
            ) AS coverBottomNorm,
            COALESCE(MAX(m.dateTakenMs), p.createdAtMs) AS latestDateMs
        FROM persons p
        INNER JOIN faces f ON f.personId = p.personId AND f.isIgnored = 0 AND f.modelVersion = :modelVersion
        INNER JOIN media_items m ON m.mediaStoreId = f.mediaStoreId AND m.isTrashed = 0
        WHERE (:includeHidden = 1 OR p.isHidden = 0)
        GROUP BY p.personId
        HAVING photoCount >= :minPhotoCount OR p.name IS NOT NULL
        ORDER BY p.isPinned DESC, (p.name IS NOT NULL) DESC, photoCount DESC, latestDateMs DESC
        """
    )
    fun observePeopleSummaries(includeHidden: Boolean, minPhotoCount: Int, modelVersion: Int): Flow<List<PersonSummaryRow>>

    @Query(
        """
        SELECT DISTINCT m.* FROM media_items m
        INNER JOIN faces f ON f.mediaStoreId = m.mediaStoreId
        WHERE f.personId = :personId AND f.isIgnored = 0 AND f.modelVersion = :modelVersion AND m.isTrashed = 0
        ORDER BY m.dateTakenMs DESC, m.mediaStoreId DESC
        """
    )
    fun observeMediaForPerson(personId: Long, modelVersion: Int): Flow<List<MediaEntity>>

    @Query(
        """
        SELECT m.* FROM media_items m
        INNER JOIN faces f ON f.mediaStoreId = m.mediaStoreId
        WHERE f.personId IN (:personIds)
          AND f.isIgnored = 0
          AND f.modelVersion = :modelVersion
          AND m.isTrashed = 0
        GROUP BY m.mediaStoreId
        HAVING COUNT(DISTINCT f.personId) = :personCount
        ORDER BY m.dateTakenMs DESC, m.mediaStoreId DESC
        """
    )
    fun observeMediaTogether(personIds: List<Long>, personCount: Int, modelVersion: Int): Flow<List<MediaEntity>>

    @Query("SELECT * FROM persons WHERE personId = :personId LIMIT 1")
    fun observePerson(personId: Long): Flow<PersonEntity?>

    @Query("SELECT * FROM persons WHERE personId = :personId LIMIT 1")
    suspend fun getPersonById(personId: Long): PersonEntity?

    @Query("SELECT * FROM persons")
    suspend fun getAllPersons(): List<PersonEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertPerson(person: PersonEntity): Long

    @Query("UPDATE persons SET name = :name WHERE personId = :personId")
    suspend fun renamePerson(personId: Long, name: String?)

    @Query("UPDATE persons SET isHidden = :hidden WHERE personId = :personId")
    suspend fun setHidden(personId: Long, hidden: Boolean)

    @Query("UPDATE persons SET isPinned = :pinned WHERE personId = :personId")
    suspend fun setPinned(personId: Long, pinned: Boolean)

    @Query("UPDATE persons SET coverFaceId = :faceId WHERE personId = :personId")
    suspend fun setCoverFace(personId: Long, faceId: Long?)

    @Query("DELETE FROM persons WHERE personId IN (:personIds)")
    suspend fun deletePersons(personIds: List<Long>)

    @Query(
        """
        DELETE FROM persons
        WHERE name IS NULL
          AND personId NOT IN (SELECT DISTINCT personId FROM faces WHERE personId IS NOT NULL AND isIgnored = 0)
        """
    )
    suspend fun deleteEmptyUnnamedPersons()
}
