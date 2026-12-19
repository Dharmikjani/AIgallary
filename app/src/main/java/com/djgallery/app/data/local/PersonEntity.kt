package com.djgallery.app.data.local

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "persons")
data class PersonEntity(
    @PrimaryKey(autoGenerate = true)
    val personId: Long = 0L,
    val name: String? = null,
    val coverFaceId: Long? = null,
    val isHidden: Boolean = false,
    val isPinned: Boolean = false,
    val createdAtMs: Long = System.currentTimeMillis()
)
