package com.djgallery.app.data.media

import android.content.Context
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

data class MediaExifDetails(
    val cameraModel: String? = null,
    val fNumber: String? = null,
    val exposureTime: String? = null,
    val iso: String? = null,
    val focalLength: String? = null,
    val gpsLocation: String? = null,
    val dateText: String? = null
)

object ExifReader {
    suspend fun readDetails(context: Context, uriString: String, isVideo: Boolean): MediaExifDetails =
        withContext(Dispatchers.IO) {
            if (isVideo) return@withContext MediaExifDetails()
            try {
                val uri = Uri.parse(uriString)
                context.contentResolver.openInputStream(uri)?.use { stream ->
                    val exif = ExifInterface(stream)
                    val make = exif.getAttribute(ExifInterface.TAG_MAKE)?.trim().orEmpty()
                    val model = exif.getAttribute(ExifInterface.TAG_MODEL)?.trim().orEmpty()
                    val camera = when {
                        model.isBlank() && make.isBlank() -> null
                        model.startsWith(make, ignoreCase = true) -> model
                        make.isBlank() -> model
                        else -> "$make $model"
                    }

                    val fNum = exif.getAttribute(ExifInterface.TAG_F_NUMBER)?.toDoubleOrNull()?.let {
                        String.format("f/%.1f", it)
                    }
                    val exposure = exif.getAttribute(ExifInterface.TAG_EXPOSURE_TIME)?.toDoubleOrNull()?.let { sec ->
                        if (sec > 0.0 && sec < 1.0) "1/${(1.0 / sec).toInt()}s" else "${sec}s"
                    }
                    val iso = exif.getAttribute(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY)?.let { "ISO $it" }
                    val focal = exif.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH, -1.0)
                        .takeIf { it > 0.0 }
                        ?.let { String.format("%.1f mm", it) }
                    val latLong = exif.latLong?.let {
                        String.format("%.4f, %.4f", it[0], it[1])
                    }
                    val date = exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)
                        ?: exif.getAttribute(ExifInterface.TAG_DATETIME)

                    MediaExifDetails(
                        cameraModel = camera,
                        fNumber = fNum,
                        exposureTime = exposure,
                        iso = iso,
                        focalLength = focal,
                        gpsLocation = latLong,
                        dateText = date
                    )
                } ?: MediaExifDetails()
            } catch (_: Exception) {
                MediaExifDetails()
            }
        }
}
