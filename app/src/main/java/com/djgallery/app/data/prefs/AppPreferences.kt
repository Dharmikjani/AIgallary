package com.djgallery.app.data.prefs

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class StrictnessLevel(
    val label: String,
    val description: String
) {
    STRICT(
        label = "Strict",
        description = "Prevents mixing similar siblings or lookalikes"
    ),
    BALANCED(
        label = "Balanced",
        description = "Best everyday balance for lighting and glasses"
    ),
    LOOSE(
        label = "Broad",
        description = "Matches older photos and tougher side angles"
    );

    companion object {
        fun fromOrdinal(ordinal: Int): StrictnessLevel =
            entries.getOrElse(ordinal) { BALANCED }
    }
}

enum class ScanSpeedMode(
    val label: String,
    val modelAsset: String,
    val description: String
) {
    EXTREME(
        label = "Max (10G)",
        modelAsset = "models/det_10g.onnx",
        description = "SCRFD-10G: slower, finds smaller & side faces"
    ),
    BALANCED(
        label = "Fast (2.5G)",
        modelAsset = "models/scrfd_2.5g_bnkps.onnx",
        description = "SCRFD-2.5G: faster everyday face finding"
    );

    companion object {
        fun fromOrdinal(ordinal: Int): ScanSpeedMode =
            entries.getOrElse(ordinal) { EXTREME }
    }
}

enum class RecognizerProfile(
    val label: String,
    val modelAsset: String,
    val useBgr: Boolean,
    val modelVersion: Int,
    val description: String
) {
    EXTREME_ADAFACE(
        label = "Max Accuracy (AdaFace)",
        modelAsset = "models/adaface_ir_101.onnx",
        useBgr = true,
        modelVersion = 2,
        description = "AdaFace IR-101 • Best accuracy, slow on phone"
    ),
    FAST_MBF(
        label = "Fast (w600k_mbf)",
        modelAsset = "models/w600k_mbf.onnx",
        useBgr = false,
        modelVersion = 3,
        description = "w600k_mbf • Recommended fast phone mode"
    );

    companion object {
        fun fromOrdinal(ordinal: Int): RecognizerProfile =
            entries.getOrElse(ordinal) { EXTREME_ADAFACE }
    }
}

enum class AlbumSortMode(val label: String) {
    NEWEST("Newest"),
    NAME("Name"),
    COUNT("Most items");

    companion object {
        fun fromOrdinal(ordinal: Int): AlbumSortMode =
            entries.getOrElse(ordinal) { NEWEST }
    }
}

enum class ThemeMode(val label: String) {
    DARK("AMOLED Dark"),
    LIGHT("Light"),
    SYSTEM("Follow System");

    companion object {
        fun fromOrdinal(ordinal: Int): ThemeMode =
            entries.getOrElse(ordinal) { DARK }
    }
}

data class GallerySettings(
    val gridColumns: Int = 4,
    val strictness: StrictnessLevel = StrictnessLevel.BALANCED,
    val scanSpeedMode: ScanSpeedMode = ScanSpeedMode.EXTREME,
    val recognizerProfile: RecognizerProfile = RecognizerProfile.EXTREME_ADAFACE,
    val enableFlipTta: Boolean = true,
    val enableSmartZoom: Boolean = false,
    val includeVideosInFaceScan: Boolean = false,
    val albumSortMode: AlbumSortMode = AlbumSortMode.NEWEST,
    val minPhotosForUnnamed: Int = 2,
    val requireCharging: Boolean = false,
    val autoScanNewPhotos: Boolean = true,
    val hideClutterInTimeline: Boolean = false,
    val skipClutterInFaceScan: Boolean = false,
    val showHiddenPeople: Boolean = false,
    val themeMode: ThemeMode = ThemeMode.DARK,
    val lastScanError: String? = null
)

class AppPreferences(context: Context) {
    private val prefs = context.getSharedPreferences("dj_gallery_prefs", Context.MODE_PRIVATE)

    private val _settings = MutableStateFlow(readSettings())
    val settings: StateFlow<GallerySettings> = _settings.asStateFlow()

    private fun readSettings(): GallerySettings {
        return GallerySettings(
            gridColumns = prefs.getInt(KEY_GRID_COLUMNS, 4).coerceIn(3, 5),
            strictness = StrictnessLevel.fromOrdinal(prefs.getInt(KEY_STRICTNESS, StrictnessLevel.BALANCED.ordinal)),
            scanSpeedMode = ScanSpeedMode.fromOrdinal(prefs.getInt(KEY_SCAN_SPEED, ScanSpeedMode.EXTREME.ordinal)),
            recognizerProfile = RecognizerProfile.fromOrdinal(prefs.getInt(KEY_RECOGNIZER_PROFILE, RecognizerProfile.EXTREME_ADAFACE.ordinal)),
            enableFlipTta = prefs.getBoolean(KEY_ENABLE_FLIP_TTA, true),
            enableSmartZoom = prefs.getBoolean(KEY_ENABLE_SMART_ZOOM, false),
            includeVideosInFaceScan = prefs.getBoolean(KEY_INCLUDE_VIDEOS_SCAN, false),
            albumSortMode = AlbumSortMode.fromOrdinal(prefs.getInt(KEY_ALBUM_SORT, AlbumSortMode.NEWEST.ordinal)),
            minPhotosForUnnamed = prefs.getInt(KEY_MIN_PHOTOS_UNNAMED, 2).coerceIn(1, 5),
            requireCharging = prefs.getBoolean(KEY_REQUIRE_CHARGING, false),
            autoScanNewPhotos = prefs.getBoolean(KEY_AUTO_SCAN, true),
            hideClutterInTimeline = prefs.getBoolean(KEY_HIDE_CLUTTER, false),
            skipClutterInFaceScan = prefs.getBoolean(KEY_SKIP_CLUTTER_SCAN, false),
            showHiddenPeople = prefs.getBoolean(KEY_SHOW_HIDDEN, false),
            themeMode = ThemeMode.fromOrdinal(prefs.getInt(KEY_THEME_MODE, ThemeMode.DARK.ordinal)),
            lastScanError = prefs.getString(KEY_LAST_SCAN_ERROR, null)
        )
    }

    fun setGridColumns(columns: Int) {
        val clamped = columns.coerceIn(3, 5)
        prefs.edit().putInt(KEY_GRID_COLUMNS, clamped).apply()
        _settings.value = _settings.value.copy(gridColumns = clamped)
    }

    fun setStrictness(level: StrictnessLevel) {
        prefs.edit().putInt(KEY_STRICTNESS, level.ordinal).apply()
        _settings.value = _settings.value.copy(strictness = level)
    }

    fun setScanSpeedMode(mode: ScanSpeedMode) {
        prefs.edit().putInt(KEY_SCAN_SPEED, mode.ordinal).apply()
        _settings.value = _settings.value.copy(scanSpeedMode = mode)
    }

    fun setRecognizerProfile(profile: RecognizerProfile) {
        prefs.edit().putInt(KEY_RECOGNIZER_PROFILE, profile.ordinal).apply()
        _settings.value = _settings.value.copy(recognizerProfile = profile)
    }

    fun setEnableFlipTta(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_ENABLE_FLIP_TTA, enabled).apply()
        _settings.value = _settings.value.copy(enableFlipTta = enabled)
    }

    fun setEnableSmartZoom(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_ENABLE_SMART_ZOOM, enabled).apply()
        _settings.value = _settings.value.copy(enableSmartZoom = enabled)
    }

    fun setIncludeVideosInFaceScan(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_INCLUDE_VIDEOS_SCAN, enabled).apply()
        _settings.value = _settings.value.copy(includeVideosInFaceScan = enabled)
    }

    fun setAlbumSortMode(mode: AlbumSortMode) {
        prefs.edit().putInt(KEY_ALBUM_SORT, mode.ordinal).apply()
        _settings.value = _settings.value.copy(albumSortMode = mode)
    }

    fun setMinPhotosForUnnamed(count: Int) {
        val clamped = count.coerceIn(1, 5)
        prefs.edit().putInt(KEY_MIN_PHOTOS_UNNAMED, clamped).apply()
        _settings.value = _settings.value.copy(minPhotosForUnnamed = clamped)
    }

    fun setRequireCharging(requireCharging: Boolean) {
        prefs.edit().putBoolean(KEY_REQUIRE_CHARGING, requireCharging).apply()
        _settings.value = _settings.value.copy(requireCharging = requireCharging)
    }

    fun setAutoScanNewPhotos(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_AUTO_SCAN, enabled).apply()
        _settings.value = _settings.value.copy(autoScanNewPhotos = enabled)
    }

    fun setHideClutterInTimeline(hide: Boolean) {
        prefs.edit().putBoolean(KEY_HIDE_CLUTTER, hide).apply()
        _settings.value = _settings.value.copy(hideClutterInTimeline = hide)
    }

    fun setSkipClutterInFaceScan(skip: Boolean) {
        prefs.edit().putBoolean(KEY_SKIP_CLUTTER_SCAN, skip).apply()
        _settings.value = _settings.value.copy(skipClutterInFaceScan = skip)
    }

    fun setShowHiddenPeople(show: Boolean) {
        prefs.edit().putBoolean(KEY_SHOW_HIDDEN, show).apply()
        _settings.value = _settings.value.copy(showHiddenPeople = show)
    }

    fun setThemeMode(mode: ThemeMode) {
        prefs.edit().putInt(KEY_THEME_MODE, mode.ordinal).apply()
        _settings.value = _settings.value.copy(themeMode = mode)
    }

    fun setLastScanError(error: String?) {
        prefs.edit().putString(KEY_LAST_SCAN_ERROR, error).apply()
        _settings.value = _settings.value.copy(lastScanError = error)
    }

    private companion object {
        const val KEY_GRID_COLUMNS = "grid_columns"
        const val KEY_STRICTNESS = "strictness"
        const val KEY_SCAN_SPEED = "scan_speed_mode"
        const val KEY_RECOGNIZER_PROFILE = "recognizer_profile"
        const val KEY_ENABLE_FLIP_TTA = "enable_flip_tta"
        const val KEY_ENABLE_SMART_ZOOM = "enable_smart_zoom"
        const val KEY_INCLUDE_VIDEOS_SCAN = "include_videos_in_face_scan"
        const val KEY_ALBUM_SORT = "album_sort_mode"
        const val KEY_MIN_PHOTOS_UNNAMED = "min_photos_unnamed"
        const val KEY_REQUIRE_CHARGING = "require_charging"
        const val KEY_AUTO_SCAN = "auto_scan_new_photos"
        const val KEY_HIDE_CLUTTER = "hide_clutter_timeline"
        const val KEY_SKIP_CLUTTER_SCAN = "skip_clutter_face_scan"
        const val KEY_SHOW_HIDDEN = "show_hidden_people"
        const val KEY_THEME_MODE = "theme_mode"
        const val KEY_LAST_SCAN_ERROR = "last_scan_error"
    }
}
