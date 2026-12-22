package com.djgallery.app.data.local

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

data class FaceWithPersonRow(
    val faceId: Long,
    val mediaStoreId: Long,
    val leftNorm: Float,
    val topNorm: Float,
    val rightNorm: Float,
    val bottomNorm: Float,
    val detScore: Float,
    val qualityScore: Float,
    val personId: Long?,
    val personName: String?,
    val assignmentSource: Int,
    val isManualBox: Boolean,
    val isIgnored: Boolean,
    val videoTimestampMs: Long?
)

@Dao
interface FaceDao {
    @Query(
        """
        SELECT
            f.faceId, f.mediaStoreId,
            f.leftNorm, f.topNorm, f.rightNorm, f.bottomNorm,
            f.detScore, f.qualityScore,
            f.personId, p.name AS personName,
            f.assignmentSource, f.isManualBox, f.isIgnored, f.videoTimestampMs
        FROM faces f
        LEFT JOIN persons p ON f.personId = p.personId
        WHERE f.mediaStoreId = :mediaStoreId AND f.isIgnored = 0 AND f.modelVersion = :modelVersion
        ORDER BY COALESCE(f.videoTimestampMs, 0) ASC, f.leftNorm ASC
        """
    )
    fun observeFacesForMedia(mediaStoreId: Long, modelVersion: Int): Flow<List<FaceWithPersonRow>>

    @Query("SELECT COUNT(*) FROM faces WHERE isIgnored = 0 AND modelVersion = :modelVersion")
    fun observeTotalFaceCount(modelVersion: Int): Flow<Int>

    @Query("SELECT * FROM faces WHERE mediaStoreId = :mediaStoreId")
    suspend fun getFacesForMedia(mediaStoreId: Long): List<FaceEntity>

    @Query("SELECT * FROM faces WHERE isIgnored = 0")
    suspend fun getAllActiveFaces(): List<FaceEntity>

    @Query("SELECT * FROM faces WHERE personId = :personId AND isIgnored = 0")
    suspend fun getFacesByPerson(personId: Long): List<FaceEntity>

    @Query("SELECT * FROM faces WHERE faceId = :faceId LIMIT 1")
    suspend fun getFaceById(faceId: Long): FaceEntity?

    @Query("SELECT * FROM faces WHERE faceId IN (:faceIds)")
    suspend fun getFacesByIds(faceIds: List<Long>): List<FaceEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertFace(face: FaceEntity): Long

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertFaces(faces: List<FaceEntity>): List<Long>

    @Query(
        """
        DELETE FROM faces
        WHERE mediaStoreId = :mediaStoreId
          AND modelVersion = :modelVersion
          AND isManualBox = 0
          AND assignmentSource = 0
        """
    )
    suspend fun deleteAutoFacesForMedia(mediaStoreId: Long, modelVersion: Int)

    @Query("SELECT * FROM negative_constraints WHERE faceId = :faceId")
    suspend fun getNegativeConstraintsForFace(faceId: Long): List<NegativeConstraintEntity>

    @Query("UPDATE faces SET personId = :personId, assignmentSource = :source WHERE faceId = :faceId")
    suspend fun updateFaceAssignment(faceId: Long, personId: Long?, source: Int)

    @Query("UPDATE faces SET personId = :targetPersonId WHERE personId IN (:sourcePersonIds)")
    suspend fun reassignAllPersonFaces(sourcePersonIds: List<Long>, targetPersonId: Long)

    @Query("UPDATE faces SET personId = :newPersonId, assignmentSource = :source WHERE faceId IN (:faceIds)")
    suspend fun updateFacesAssignment(faceIds: List<Long>, newPersonId: Long?, source: Int)

    @Query("UPDATE faces SET isIgnored = :ignored, personId = NULL WHERE faceId = :faceId")
    suspend fun setFaceIgnored(faceId: Long, ignored: Boolean)

    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insertNegativeConstraint(constraint: NegativeConstraintEntity)

    @Query("DELETE FROM negative_constraints WHERE faceId = :faceId AND blockedPersonId = :blockedPersonId")
    suspend fun deleteNegativeConstraint(faceId: Long, blockedPersonId: Long)

    @Query("SELECT * FROM negative_constraints")
    suspend fun getAllNegativeConstraints(): List<NegativeConstraintEntity>

    @Query("UPDATE OR IGNORE negative_constraints SET blockedPersonId = :targetPersonId WHERE blockedPersonId IN (:sourcePersonIds)")
    suspend fun moveNegativeConstraints(sourcePersonIds: List<Long>, targetPersonId: Long)

    @Query("DELETE FROM negative_constraints WHERE blockedPersonId IN (:sourcePersonIds)")
    suspend fun deleteNegativeConstraintsForPersons(sourcePersonIds: List<Long>)

    @Query(
        """
        DELETE FROM negative_constraints
        WHERE blockedPersonId = :targetPersonId
          AND faceId IN (SELECT faceId FROM faces WHERE personId = :targetPersonId)
        """
    )
    suspend fun deleteSelfNegativeConstraints(targetPersonId: Long)
}
