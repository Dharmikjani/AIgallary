package com.djgallery.app.data.local

import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(
    tableName = "faces",
    foreignKeys = [
        ForeignKey(
            entity = MediaEntity::class,
            parentColumns = ["mediaStoreId"],
            childColumns = ["mediaStoreId"],
            onDelete = ForeignKey.CASCADE
        ),
        ForeignKey(
            entity = PersonEntity::class,
            parentColumns = ["personId"],
            childColumns = ["personId"],
            onDelete = ForeignKey.SET_NULL
        )
    ],
    indices = [
        Index(value = ["mediaStoreId"]),
        Index(value = ["personId"]),
        Index(value = ["isIgnored", "personId"])
    ]
)
data class FaceEntity(
    @PrimaryKey(autoGenerate = true)
    val faceId: Long = 0L,
    val mediaStoreId: Long,
    val leftNorm: Float,
    val topNorm: Float,
    val rightNorm: Float,
    val bottomNorm: Float,
    val leftEyeX: Float,
    val leftEyeY: Float,
    val rightEyeX: Float,
    val rightEyeY: Float,
    val noseX: Float,
    val noseY: Float,
    val mouthLeftX: Float,
    val mouthLeftY: Float,
    val mouthRightX: Float,
    val mouthRightY: Float,
    val detScore: Float,
    val qualityScore: Float,
    val embedding: ByteArray?,
    val personId: Long? = null,
    val assignmentSource: Int = SOURCE_AUTO,
    val isManualBox: Boolean = false,
    val isIgnored: Boolean = false,
    val modelVersion: Int = 1,
    val videoTimestampMs: Long? = null
) {
    companion object {
        const val SOURCE_AUTO = 0
        const val SOURCE_USER_CONFIRMED = 1
        const val SOURCE_MANUAL_TAG = 2
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is FaceEntity) return false
        return faceId == other.faceId &&
            mediaStoreId == other.mediaStoreId &&
            personId == other.personId &&
            assignmentSource == other.assignmentSource &&
            isIgnored == other.isIgnored
    }

    override fun hashCode(): Int {
        var result = faceId.hashCode()
        result = 31 * result + mediaStoreId.hashCode()
        result = 31 * result + (personId?.hashCode() ?: 0)
        return result
    }
}
