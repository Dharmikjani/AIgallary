package com.djgallery.app.ui

import android.app.Application
import android.app.PendingIntent
import android.content.Intent
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.work.WorkInfo
import androidx.work.WorkManager
import com.djgallery.app.DJGalleryApplication
import com.djgallery.app.ai.DuplicateGroup
import com.djgallery.app.ai.FaceEngine
import com.djgallery.app.ai.FaceIndexWorker
import com.djgallery.app.ai.HashedPhoto
import com.djgallery.app.ai.ImageDecoder
import com.djgallery.app.ai.MultiAnchorClusteringCore
import com.djgallery.app.ai.PerceptualHash
import com.djgallery.app.ai.RejectionUndoSnapshot
import com.djgallery.app.ai.ScanMetrics
import com.djgallery.app.data.local.AlbumSummaryRow
import com.djgallery.app.data.local.FaceWithPersonRow
import com.djgallery.app.data.local.IndexProgressRow
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.local.PersonEntity
import com.djgallery.app.data.local.PersonSummaryRow
import com.djgallery.app.data.media.MediaRepository
import com.djgallery.app.data.prefs.AlbumSortMode
import com.djgallery.app.data.prefs.GallerySettings
import com.djgallery.app.data.prefs.RecognizerProfile
import com.djgallery.app.data.prefs.ScanSpeedMode
import com.djgallery.app.data.prefs.StrictnessLevel
import com.djgallery.app.data.prefs.ThemeMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.FlowPreview
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.debounce
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

@OptIn(FlowPreview::class, kotlinx.coroutines.ExperimentalCoroutinesApi::class)
class GalleryViewModel(application: Application) : AndroidViewModel(application) {
    private val app = application as DJGalleryApplication
    private val mediaRepo = app.mediaRepository
    private val prefs = app.preferences
    private val faceDao = app.database.faceDao()
    private val personDao = app.database.personDao()
    private val faceEngine = app.faceEngine
    private val clustering = app.clusteringManager
    private val scanCoordinator = app.faceScanCoordinator

    val settings: StateFlow<GallerySettings> = prefs.settings

    val allMedia: StateFlow<List<MediaEntity>> = mediaRepo.observeAllActive()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val timelineMedia: StateFlow<List<MediaEntity>> = combine(allMedia, settings) { list, s ->
        if (s.hideClutterInTimeline) list.filterNot { MediaRepository.isClutterItem(it) }
        else list
    }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val clutterCount: StateFlow<Int> = allMedia
        .map { list -> list.count { MediaRepository.isClutterItem(it) } }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), 0)

    val favorites: StateFlow<List<MediaEntity>> = mediaRepo.observeFavorites()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val videos: StateFlow<List<MediaEntity>> = mediaRepo.observeVideos()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val trashed: StateFlow<List<MediaEntity>> = mediaRepo.observeTrashed()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val albums: StateFlow<List<AlbumSummaryRow>> = combine(
        mediaRepo.observeAlbums(),
        settings
    ) { list, s ->
        when (s.albumSortMode) {
            AlbumSortMode.NEWEST -> list.sortedByDescending { it.latestDateMs }
            AlbumSortMode.NAME -> list.sortedBy { it.bucketName.lowercase() }
            AlbumSortMode.COUNT -> list.sortedByDescending { it.itemCount }
        }
    }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val indexProgress: StateFlow<IndexProgressRow> = settings
        .flatMapLatest { s ->
            mediaRepo.observeFaceIndexProgress(
                modelVersion = s.recognizerProfile.modelVersion,
                includeVideos = s.includeVideosInFaceScan
            )
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), IndexProgressRow(0, 0, 0, 0))

    val totalFaceCount: StateFlow<Int> = settings
        .flatMapLatest { s ->
            faceDao.observeTotalFaceCount(s.recognizerProfile.modelVersion)
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), 0)

    val indexWorkState: StateFlow<WorkInfo.State?> = WorkManager.getInstance(app)
        .getWorkInfosForUniqueWorkFlow(FaceIndexWorker.WORK_NAME)
        .map { infos -> infos.firstOrNull()?.state }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), null)

    val scanStatusMessage: StateFlow<String?> = scanCoordinator.statusMessage
    val scanMetrics: StateFlow<ScanMetrics> = scanCoordinator.metrics

    val isIndexingRunning: StateFlow<Boolean> = combine(
        scanCoordinator.isScanning,
        indexWorkState
    ) { localRunning, workState ->
        localRunning || workState == WorkInfo.State.RUNNING || workState == WorkInfo.State.ENQUEUED
    }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), false)

    private val _peopleSearch = MutableStateFlow("")
    val peopleSearch: StateFlow<String> = _peopleSearch.asStateFlow()

    val people: StateFlow<List<PersonSummaryRow>> = settings
        .flatMapLatest { s ->
            personDao.observePeopleSummaries(
                includeHidden = s.showHiddenPeople,
                minPhotoCount = s.minPhotosForUnnamed,
                modelVersion = s.recognizerProfile.modelVersion
            )
        }
        .combine(_peopleSearch) { list, query ->
            val q = query.trim()
            if (q.isEmpty()) list
            else list.filter { (it.name ?: "Unnamed").contains(q, ignoreCase = true) }
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val allPersonsForPicker: StateFlow<List<PersonSummaryRow>> = settings
        .flatMapLatest { s ->
            personDao.observePeopleSummaries(
                includeHidden = true,
                minPhotoCount = 1,
                modelVersion = s.recognizerProfile.modelVersion
            )
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val singlePhotoPeople: StateFlow<List<PersonSummaryRow>> =
        allPersonsForPicker.map { list ->
            list.filter { it.name == null && it.photoCount == 1 }
        }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    private val _selectedMediaIds = MutableStateFlow<Set<Long>>(emptySet())
    val selectedMediaIds: StateFlow<Set<Long>> = _selectedMediaIds.asStateFlow()

    private val _isReclustering = MutableStateFlow(false)
    val isReclustering: StateFlow<Boolean> = _isReclustering.asStateFlow()

    private val _statusBanner = MutableStateFlow<String?>(null)
    val statusBanner: StateFlow<String?> = _statusBanner.asStateFlow()

    private val _pendingRejectionUndo = MutableStateFlow<RejectionUndoSnapshot?>(null)
    val pendingRejectionUndo: StateFlow<RejectionUndoSnapshot?> = _pendingRejectionUndo.asStateFlow()

    private val _similarWrongFacesPrompt = MutableStateFlow<Pair<Long, List<MultiAnchorClusteringCore.SimilarFaceCandidate>>?>(null)
    val similarWrongFacesPrompt: StateFlow<Pair<Long, List<MultiAnchorClusteringCore.SimilarFaceCandidate>>?> =
        _similarWrongFacesPrompt.asStateFlow()

    // Duplicate & blur cleanup state
    private val _duplicateGroups = MutableStateFlow<List<DuplicateGroup>>(emptyList())
    val duplicateGroups: StateFlow<List<DuplicateGroup>> = _duplicateGroups.asStateFlow()

    private val _cleanupScanning = MutableStateFlow(false)
    val cleanupScanning: StateFlow<Boolean> = _cleanupScanning.asStateFlow()

    private val _cleanupProgress = MutableStateFlow(0f)
    val cleanupProgress: StateFlow<Float> = _cleanupProgress.asStateFlow()

    private var cleanupJob: Job? = null
    private var observerStarted = false

    fun onMediaPermissionGranted() {
        viewModelScope.launch {
            mediaRepo.syncWithMediaStore()
            maybeAutoEnqueueScan()
            if (!observerStarted) {
                observerStarted = true
                launch {
                    mediaRepo.observeMediaStoreChanges()
                        .debounce(1500L)
                        .collect {
                            mediaRepo.syncWithMediaStore()
                            maybeAutoEnqueueScan()
                        }
                }
            }
        }
    }

    private suspend fun maybeAutoEnqueueScan() {
        val current = settings.value
        if (!current.autoScanNewPhotos) return
        val hasPending = app.database.mediaDao()
            .getPendingForFaceScan(
                modelVersion = current.recognizerProfile.modelVersion,
                includeVideos = current.includeVideosInFaceScan,
                limit = 1
            )
            .isNotEmpty()
        if (hasPending) {
            scanCoordinator.startScan(forceImmediate = false)
        }
    }

    fun syncNow() {
        viewModelScope.launch {
            mediaRepo.syncWithMediaStore()
            maybeAutoEnqueueScan()
        }
    }

    fun startFaceScan() {
        scanCoordinator.startScan(forceImmediate = true)
    }

    fun pauseFaceScan() {
        scanCoordinator.pauseScan()
    }

    fun reclusterAll() {
        if (_isReclustering.value) return
        viewModelScope.launch {
            _isReclustering.value = true
            try {
                val s = settings.value
                clustering.reclusterAll(s.strictness, s.recognizerProfile.modelVersion)
                _statusBanner.value = "Re-clustered people with ${s.strictness.label} mode"
            } finally {
                _isReclustering.value = false
            }
        }
    }

    fun resetAndRescanAll() {
        viewModelScope.launch {
            scanCoordinator.pauseScan()
            app.database.mediaDao().resetAllFaceScans()
            scanCoordinator.startScan(forceImmediate = true)
            _statusBanner.value = "Full offline face rescan started"
        }
    }

    fun clearStatusBanner() {
        _statusBanner.value = null
    }

    fun postBanner(message: String) {
        _statusBanner.value = message
    }

    fun setPeopleSearch(query: String) {
        _peopleSearch.value = query
    }

    fun toggleMediaSelection(mediaStoreId: Long) {
        val current = _selectedMediaIds.value
        _selectedMediaIds.value = if (mediaStoreId in current) {
            current - mediaStoreId
        } else {
            current + mediaStoreId
        }
    }

    fun toggleDaySelection(dayIds: List<Long>) {
        val current = _selectedMediaIds.value
        val allSelected = dayIds.isNotEmpty() && dayIds.all { it in current }
        _selectedMediaIds.value = if (allSelected) {
            current - dayIds.toSet()
        } else {
            current + dayIds
        }
    }

    fun selectAll(ids: Collection<Long>) {
        _selectedMediaIds.value = ids.toSet()
    }

    fun clearMediaSelection() {
        _selectedMediaIds.value = emptySet()
    }

    fun observeAlbumMedia(bucketId: Long): Flow<List<MediaEntity>> =
        mediaRepo.observeByBucket(bucketId)

    fun observePersonMedia(personId: Long): Flow<List<MediaEntity>> =
        settings.flatMapLatest { s ->
            personDao.observeMediaForPerson(personId, s.recognizerProfile.modelVersion)
        }

    fun observePerson(personId: Long): Flow<PersonEntity?> =
        personDao.observePerson(personId)

    fun observeFacesForMedia(mediaStoreId: Long): Flow<List<FaceWithPersonRow>> =
        settings.flatMapLatest { s ->
            faceDao.observeFacesForMedia(mediaStoreId, s.recognizerProfile.modelVersion)
        }

    fun setGridColumns(cols: Int) = prefs.setGridColumns(cols)
    fun setStrictness(level: StrictnessLevel) = prefs.setStrictness(level)
    fun setScanSpeedMode(mode: ScanSpeedMode) = prefs.setScanSpeedMode(mode)
    fun setRecognizerProfile(profile: RecognizerProfile) = prefs.setRecognizerProfile(profile)
    fun setEnableFlipTta(enabled: Boolean) = prefs.setEnableFlipTta(enabled)
    fun setIncludeVideosInFaceScan(enabled: Boolean) = prefs.setIncludeVideosInFaceScan(enabled)
    fun setAlbumSortMode(mode: AlbumSortMode) = prefs.setAlbumSortMode(mode)
    fun setMinPhotosForUnnamed(count: Int) = prefs.setMinPhotosForUnnamed(count)
    fun setRequireCharging(requireCharging: Boolean) = prefs.setRequireCharging(requireCharging)
    fun setAutoScanNewPhotos(enabled: Boolean) = prefs.setAutoScanNewPhotos(enabled)
    fun setHideClutterInTimeline(hide: Boolean) = prefs.setHideClutterInTimeline(hide)
    fun setSkipClutterInFaceScan(skip: Boolean) = prefs.setSkipClutterInFaceScan(skip)
    fun setShowHiddenPeople(show: Boolean) = prefs.setShowHiddenPeople(show)
    fun setThemeMode(mode: ThemeMode) = prefs.setThemeMode(mode)

    fun renamePerson(personId: Long, newName: String?) {
        viewModelScope.launch {
            clustering.renamePerson(personId, newName)
        }
    }

    fun setPersonHidden(personId: Long, hidden: Boolean) {
        viewModelScope.launch {
            clustering.setPersonHidden(personId, hidden)
        }
    }

    fun setPersonPinned(personId: Long, pinned: Boolean) {
        viewModelScope.launch {
            clustering.setPersonPinned(personId, pinned)
        }
    }

    fun setPersonCoverFace(personId: Long, faceId: Long) {
        viewModelScope.launch {
            personDao.setCoverFace(personId, faceId)
            _statusBanner.value = "Updated person cover photo"
        }
    }

    fun setPersonCoverFromMedia(personId: Long, mediaStoreId: Long) {
        viewModelScope.launch {
            val face = faceDao.getFacesForMedia(mediaStoreId).firstOrNull { it.personId == personId && !it.isIgnored }
            if (face != null) {
                personDao.setCoverFace(personId, face.faceId)
                _statusBanner.value = "Updated person cover photo"
            }
        }
    }

    fun mergePersons(sourceIds: List<Long>, targetId: Long) {
        viewModelScope.launch {
            val s = settings.value
            val res = clustering.mergePersons(sourceIds, targetId, s.strictness, s.recognizerProfile.modelVersion)
            val suffix = if (res.autoPulledCount > 0) " (+${res.autoPulledCount} matching photos pulled)" else ""
            _statusBanner.value = "Merged ${res.mergedCount} clusters$suffix"
        }
    }

    fun rejectFaceFromPerson(faceId: Long, personId: Long) {
        viewModelScope.launch {
            val s = settings.value
            val result = clustering.rejectFacesFromPerson(
                faceIds = listOf(faceId),
                rejectedPersonId = personId,
                strictness = s.strictness,
                suggestSimilar = true,
                modelVersion = s.recognizerProfile.modelVersion
            )
            _pendingRejectionUndo.value = result.undoSnapshot
            _statusBanner.value = "Removed & blocked from this person"
            if (result.similarWrongFaces.isNotEmpty()) {
                _similarWrongFacesPrompt.value = personId to result.similarWrongFaces
            }
        }
    }

    fun rejectMediaFacesFromPerson(mediaIds: Set<Long>, personId: Long) {
        viewModelScope.launch {
            val s = settings.value
            val facesToReject = mediaIds.flatMap { mid ->
                faceDao.getFacesForMedia(mid).filter { it.personId == personId }.map { it.faceId }
            }
            if (facesToReject.isNotEmpty()) {
                val result = clustering.rejectFacesFromPerson(
                    faceIds = facesToReject,
                    rejectedPersonId = personId,
                    strictness = s.strictness,
                    suggestSimilar = true,
                    modelVersion = s.recognizerProfile.modelVersion
                )
                _pendingRejectionUndo.value = result.undoSnapshot
                _statusBanner.value = "Removed ${facesToReject.size} photos from this person"
                if (result.similarWrongFaces.isNotEmpty()) {
                    _similarWrongFacesPrompt.value = personId to result.similarWrongFaces
                }
            }
            clearMediaSelection()
        }
    }

    fun rejectSimilarWrongFaces(faceIds: List<Long>, personId: Long) {
        _similarWrongFacesPrompt.value = null
        if (faceIds.isEmpty()) return
        viewModelScope.launch {
            val s = settings.value
            val result = clustering.rejectFacesFromPerson(
                faceIds = faceIds,
                rejectedPersonId = personId,
                strictness = s.strictness,
                suggestSimilar = false,
                modelVersion = s.recognizerProfile.modelVersion
            )
            _pendingRejectionUndo.value = result.undoSnapshot
            _statusBanner.value = "Removed ${faceIds.size} similar wrong photos"
        }
    }

    fun dismissSimilarWrongFaces() {
        _similarWrongFacesPrompt.value = null
    }

    fun undoLastRejection() {
        val snap = _pendingRejectionUndo.value ?: return
        _pendingRejectionUndo.value = null
        _similarWrongFacesPrompt.value = null
        viewModelScope.launch {
            clustering.undoRejection(snap)
            _statusBanner.value = "Undid removal — restored faces"
        }
    }

    fun clearRejectionUndo() {
        _pendingRejectionUndo.value = null
    }

    fun splitMediaFacesToNewPerson(mediaIds: Set<Long>, oldPersonId: Long, newName: String?) {
        viewModelScope.launch {
            val faceIds = mediaIds.flatMap { mid ->
                faceDao.getFacesForMedia(mid).filter { it.personId == oldPersonId }.map { it.faceId }
            }
            if (faceIds.isNotEmpty()) {
                clustering.splitFacesToNewPerson(faceIds, oldPersonId, newName)
                _statusBanner.value = "Split ${faceIds.size} photos into new person"
            }
            clearMediaSelection()
        }
    }

    fun splitSingleFaceToNewPerson(faceId: Long, oldPersonId: Long?, newName: String?) {
        viewModelScope.launch {
            clustering.splitFacesToNewPerson(listOf(faceId), oldPersonId, newName)
            _statusBanner.value = "Moved face to ${newName?.trim()?.ifEmpty { null } ?: "new person"}"
        }
    }

    fun reassignFaceToPerson(faceId: Long, previousPersonId: Long?, targetPersonId: Long) {
        viewModelScope.launch {
            clustering.reassignFaceToPerson(faceId, previousPersonId, targetPersonId)
        }
    }

    fun ignoreFace(faceId: Long) {
        viewModelScope.launch {
            clustering.ignoreFace(faceId)
        }
    }

    fun ignoreMediaFacesFromPerson(mediaIds: Set<Long>, personId: Long) {
        viewModelScope.launch {
            val faceIds = mediaIds.flatMap { mid ->
                faceDao.getFacesForMedia(mid).filter { it.personId == personId }.map { it.faceId }
            }
            for (fid in faceIds) {
                clustering.ignoreFace(fid)
            }
            if (faceIds.isNotEmpty()) {
                _statusBanner.value = "Ignored ${faceIds.size} face box${if (faceIds.size == 1) "" else "es"}"
            }
            clearMediaSelection()
        }
    }

    fun addManualFaceTag(
        media: MediaEntity,
        leftNorm: Float,
        topNorm: Float,
        rightNorm: Float,
        bottomNorm: Float,
        targetPersonId: Long?,
        newPersonName: String?
    ) {
        viewModelScope.launch {
            val s = settings.value
            val id = faceEngine.addManualFaceTag(
                media = media,
                leftNorm = leftNorm,
                topNorm = topNorm,
                rightNorm = rightNorm,
                bottomNorm = bottomNorm,
                targetPersonId = targetPersonId,
                newPersonName = newPersonName,
                strictness = s.strictness,
                speedMode = s.scanSpeedMode,
                recognizerProfile = s.recognizerProfile,
                enableFlipTta = s.enableFlipTta
            )
            if (id != null) {
                _statusBanner.value = "Manual face tag added"
            }
        }
    }

    /**
     * Safe favorite request: on API 30+, only updates Room after OS confirmation succeeds
     * (via syncNow() on Activity.RESULT_OK).
     */
    fun toggleFavorite(
        items: List<MediaEntity>,
        favorite: Boolean,
        onPendingIntent: (PendingIntent) -> Unit,
        onCompletedWithoutIntent: () -> Unit = {}
    ) {
        viewModelScope.launch {
            val pending = mediaRepo.prepareFavoriteRequest(items, favorite)
            if (pending != null) {
                onPendingIntent(pending)
            } else {
                onCompletedWithoutIntent()
            }
        }
    }

    fun requestWritePermission(items: List<MediaEntity>): PendingIntent? =
        mediaRepo.buildWritePermissionIntent(items)

    fun renameMediaFile(item: MediaEntity, newBaseName: String) {
        viewModelScope.launch {
            val ok = mediaRepo.renameMediaFile(item, newBaseName)
            if (ok) {
                mediaRepo.syncWithMediaStore()
                _statusBanner.value = "File renamed"
            } else {
                _statusBanner.value = "Rename needs Android permission or different name"
            }
        }
    }

    fun copyMediaToAlbum(items: List<MediaEntity>, albumName: String) {
        viewModelScope.launch {
            var copiedCount = 0
            for (item in items) {
                if (mediaRepo.copyMediaToAlbum(item, albumName)) copiedCount++
            }
            if (copiedCount > 0) {
                mediaRepo.syncWithMediaStore()
                _statusBanner.value = "Copied $copiedCount items to $albumName"
            } else {
                _statusBanner.value = "Could not copy items"
            }
            clearMediaSelection()
        }
    }

    fun requestTrash(
        items: List<MediaEntity>,
        trash: Boolean,
        onPendingIntent: (PendingIntent) -> Unit,
        onCompletedWithoutIntent: () -> Unit
    ) {
        val pending = mediaRepo.buildTrashIntent(items, trash)
        if (pending != null) {
            onPendingIntent(pending)
        } else {
            viewModelScope.launch {
                mediaRepo.markLocalTrashed(items.map { it.mediaStoreId }, trash)
                onCompletedWithoutIntent()
            }
        }
    }

    fun requestPermanentDelete(
        items: List<MediaEntity>,
        onPendingIntent: (PendingIntent) -> Unit,
        onCompletedWithoutIntent: () -> Unit
    ) {
        val pending = mediaRepo.buildPermanentDeleteIntent(items)
        if (pending != null) {
            onPendingIntent(pending)
        } else {
            viewModelScope.launch {
                mediaRepo.removeDeletedLocally(items.map { it.mediaStoreId })
                onCompletedWithoutIntent()
            }
        }
    }

    fun startDuplicateScan() {
        cleanupJob?.cancel()
        cleanupJob = viewModelScope.launch(Dispatchers.Default) {
            _cleanupScanning.value = true
            _cleanupProgress.value = 0f
            val images = allMedia.value.filter { !it.isVideo && !it.isTrashed }
            if (images.isEmpty()) {
                _duplicateGroups.value = emptyList()
                _cleanupScanning.value = false
                return@launch
            }
            val hashed = ArrayList<HashedPhoto>(images.size)
            images.forEachIndexed { idx, media ->
                val rgb = ImageDecoder.decodeScaledRgb(app, media.contentUri, maxDim = 256)
                if (rgb != null) {
                    val hash = PerceptualHash.computeDHash(rgb)
                    val sharpness = PerceptualHash.computeSharpness(rgb)
                    hashed.add(HashedPhoto(media.mediaStoreId, hash, sharpness, media.dateTakenMs))
                }
                if (idx % 5 == 0 || idx == images.lastIndex) {
                    _cleanupProgress.value = (idx + 1).toFloat() / images.size.toFloat()
                }
            }
            _duplicateGroups.value = PerceptualHash.groupNearDuplicates(hashed)
            _cleanupScanning.value = false
        }
    }

    fun cancelDuplicateScan() {
        cleanupJob?.cancel()
        _cleanupScanning.value = false
    }

    fun buildShareIntent(items: List<MediaEntity>): Intent {
        val uris = ArrayList(items.map { Uri.parse(it.contentUri) })
        val allImages = items.all { !it.isVideo }
        val mime = if (allImages) "image/*" else "*/*"
        return if (uris.size == 1) {
            Intent(Intent.ACTION_SEND).apply {
                type = items.first().mimeType.ifBlank { mime }
                putExtra(Intent.EXTRA_STREAM, uris.first())
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        } else {
            Intent(Intent.ACTION_SEND_MULTIPLE).apply {
                type = mime
                putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        }
    }
}
