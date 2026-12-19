package com.djgallery.app.data.local

import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(
    tableName = "negative_constraints",
    foreignKeys = [
        ForeignKey(
            entity = FaceEntity::class,
            parentColumns = ["faceId"],
            childColumns = ["faceId"],
            onDelete = ForeignKey.CASCADE
        ),
        ForeignKey(
            entity = PersonEntity::class,
            parentColumns = ["personId"],
            childColumns = ["blockedPersonId"],
            onDelete = ForeignKey.CASCADE
        )
    ],
    indices = [
        Index(value = ["faceId", "blockedPersonId"], unique = true),
        Index(value = ["blockedPersonId"])
    ]
)
data class NegativeConstraintEntity(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0L,
    val faceId: Long,
    val blockedPersonId: Long,
    val createdAtMs: Long = System.currentTimeMillis()
)
