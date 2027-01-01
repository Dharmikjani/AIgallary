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
import com.djgallery.app.ai.DuplicateClusterPair
import com.djgallery.app.ai.DuplicateGroup
import com.djgallery.app.ai.FaceEngine
import com.djgallery.app.ai.FaceIndexWorker
import com.djgallery.app.ai.HashedPhoto
import com.djgallery.app.ai.ImageDecoder
import com.djgallery.app.ai.MultiAnchorClusteringCore
import com.djgallery.app.ai.PerceptualHash
import com.djgallery.app.ai.RejectionUndoSnapshot
import com.djgallery.app.ai.SamePhotoDuplicateItem
import com.djgallery.app.ai.ScanMetrics
import com.djgallery.app.ai.SmartPairSuggestion
import com.djgallery.app.ai.UniverseEngine
import com.djgallery.app.ai.UniverseSnapshot
import com.djgallery.app.data.local.AlbumSummaryRow
import com.djgallery.app.data.local.FaceEntity
import com.djgallery.app.data.local.FaceWithPersonRow
import com.djgallery.app.data.local.IndexProgressRow
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.local.NegativeConstraintEntity
import com.djgallery.app.data.local.PersonEntity
import com.djgallery.app.data.local.PersonSummaryRow
import org.json.JSONArray
import org.json.JSONObject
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
    private val mediaDao = app.database.mediaDao()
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

    val noFaces: StateFlow<List<MediaEntity>> = settings
        .flatMapLatest { s ->
            app.database.mediaDao().observeNoFaces(s.recognizerProfile.modelVersion)
        }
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

    private val _samePhotoDuplicates = MutableStateFlow<List<SamePhotoDuplicateItem>>(emptyList())
    val samePhotoDuplicates: StateFlow<List<SamePhotoDuplicateItem>> = _samePhotoDuplicates.asStateFlow()

    private val _smartPairQueue = MutableStateFlow<List<SmartPairSuggestion>>(emptyList())
    val smartPairQueue: StateFlow<List<SmartPairSuggestion>> = _smartPairQueue.asStateFlow()

    private val _duplicateClusterPairs = MutableStateFlow<List<DuplicateClusterPair>>(emptyList())
    val duplicateClusterPairs: StateFlow<List<DuplicateClusterPair>> = _duplicateClusterPairs.asStateFlow()

    private val _duplicatePairsLoading = MutableStateFlow(false)
    val duplicatePairsLoading: StateFlow<Boolean> = _duplicatePairsLoading.asStateFlow()

    private val _canUndoMerge = MutableStateFlow(false)
    val canUndoMerge: StateFlow<Boolean> = _canUndoMerge.asStateFlow()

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

    fun retryZeroFaces(scoreThreshold: Float = 0.38f) {
        scanCoordinator.retryZeroFaces(scoreThreshold)
    }

    fun reclusterAll() {
        if (_isReclustering.value) return
        viewModelScope.launch {
            _isReclustering.value = true
            try {
                val s = settings.value
                clustering.reclusterAll(s.strictness, s.recognizerProfile.modelVersion)
                _statusBanner.value = "Re-clustered people with ${s.strictness.label} mode"
            } catch (t: Throwable) {
                _statusBanner.value = "Re-cluster failed: ${t.message ?: t.javaClass.simpleName}"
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
            if (settings.value.lastScanError == null) {
                _statusBanner.value = "Full offline face rescan started"
            }
        }
    }

    fun clearLastScanError() = prefs.setLastScanError(null)

    fun exportCurationToUri(targetUri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val allMedia = app.database.mediaDao().getAllSnapshot().associateBy { it.mediaStoreId }
                val allPersons = personDao.getAllPersons()
                val personById = allPersons.associateBy { it.personId }
                val allConstraints = faceDao.getAllNegativeConstraints()
                    .groupBy({ it.faceId }, { it.blockedPersonId })

                val personsJson = JSONArray()
                for (p in allPersons) {
                    if (p.name.isNullOrBlank()) continue
                    personsJson.put(
                        JSONObject().apply {
                            put("name", p.name)
                            put("is_hidden", p.isHidden)
                            put("is_pinned", p.isPinned)
                        }
                    )
                }

                val labelsJson = JSONArray()
                val faces = faceDao.getAllActiveFaces()
                for (f in faces) {
                    val m = allMedia[f.mediaStoreId] ?: continue
                    val pName = f.personId?.let { personById[it]?.name }?.takeIf { it.isNotBlank() }
                    val blockedNames = allConstraints[f.faceId].orEmpty()
                        .mapNotNull { personById[it]?.name?.takeIf { n -> n.isNotBlank() } }
                    if (pName == null && blockedNames.isEmpty() && f.assignmentSource == FaceEntity.SOURCE_AUTO) {
                        continue
                    }
                    labelsJson.put(
                        JSONObject().apply {
                            put("file_name", m.displayName)
                            put("size_bytes", m.sizeBytes)
                            if (m.dHash != null) put("dhash", m.dHash)
                            put("date_taken_ms", m.dateTakenMs)
                            put(
                                "box",
                                JSONArray().apply {
                                    put(f.leftNorm.toDouble())
                                    put(f.topNorm.toDouble())
                                    put(f.rightNorm.toDouble())
                                    put(f.bottomNorm.toDouble())
                                }
                            )
                            if (f.videoTimestampMs != null) put("video_timestamp_ms", f.videoTimestampMs)
                            if (pName != null) put("person_name", pName)
                            put("assignment_source", f.assignmentSource)
                            put("is_ignored", f.isIgnored)
                            put("blocked_person_names", JSONArray(blockedNames))
                        }
                    )
                }

                val root = JSONObject().apply {
                    put("schema_version", 1)
                    put("exported_at_ms", System.currentTimeMillis())
                    put("persons", personsJson)
                    put("labels", labelsJson)
                }
                app.contentResolver.openOutputStream(targetUri)?.use { out ->
                    out.write(root.toString(2).toByteArray(Charsets.UTF_8))
                } ?: error("Cannot open output stream")
                _statusBanner.value = "Exported ${personsJson.length()} people & ${labelsJson.length()} labels"
            } catch (t: Throwable) {
                _statusBanner.value = "Export failed: ${t.message ?: t.javaClass.simpleName}"
            }
        }
    }

    fun importCurationFromUri(sourceUri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val raw = app.contentResolver.openInputStream(sourceUri)?.use { it.readBytes().toString(Charsets.UTF_8) }
                    ?: error("Cannot read backup file")
                val root = JSONObject(raw)
                val allMedia = app.database.mediaDao().getAllSnapshot()
                val byDhashSize = allMedia.filter { it.dHash != null && it.dHash != 0L && it.sizeBytes > 0L }
                    .associateBy { it.dHash!! to it.sizeBytes }
                val byNameSize = allMedia.filter { it.sizeBytes > 0L }
                    .associateBy { it.displayName to it.sizeBytes }

                val personCache = personDao.getAllPersons()
                    .filter { !it.name.isNullOrBlank() }
                    .associateBy({ it.name!! }, { it.personId })
                    .toMutableMap()

                suspend fun ensurePerson(name: String, hidden: Boolean = false, pinned: Boolean = false): Long {
                    val existingId = personCache[name]
                    if (existingId != null) {
                        if (hidden) personDao.setHidden(existingId, true)
                        if (pinned) personDao.setPinned(existingId, true)
                        return existingId
                    }
                    val newId = personDao.insertPerson(
                        PersonEntity(name = name, isHidden = hidden, isPinned = pinned)
                    )
                    personCache[name] = newId
                    return newId
                }

                var restoredPersons = 0
                val personsArr = root.optJSONArray("persons") ?: JSONArray()
                for (i in 0 until personsArr.length()) {
                    val p = personsArr.optJSONObject(i) ?: continue
                    val nm = p.optString("name", "").trim()
                    if (nm.isNotEmpty()) {
                        ensurePerson(nm, p.optBoolean("is_hidden", false), p.optBoolean("is_pinned", false))
                        restoredPersons++
                    }
                }

                var restoredLabels = 0
                val labelsArr = root.optJSONArray("labels") ?: JSONArray()
                for (i in 0 until labelsArr.length()) {
                    val lb = labelsArr.optJSONObject(i) ?: continue
                    val size = lb.optLong("size_bytes", 0L)
                    val dhash = if (lb.has("dhash") && !lb.isNull("dhash")) lb.optLong("dhash", 0L) else 0L
                    val fname = lb.optString("file_name", "")
                    val media = (if (dhash != 0L && size > 0L) byDhashSize[dhash to size] else null)
                        ?: (if (fname.isNotEmpty() && size > 0L) byNameSize[fname to size] else null)
                        ?: continue

                    val box = lb.optJSONArray("box") ?: continue
                    if (box.length() != 4) continue
                    val bl = box.optDouble(0).toFloat()
                    val bt = box.optDouble(1).toFloat()
                    val br = box.optDouble(2).toFloat()
                    val bb = box.optDouble(3).toFloat()
                    val tsMs = if (lb.has("video_timestamp_ms") && !lb.isNull("video_timestamp_ms")) {
                        lb.optLong("video_timestamp_ms")
                    } else null

                    val faceCands = faceDao.getFacesForMedia(media.mediaStoreId)
                    val matched = faceCands.filter { fc ->
                        val tsOk = tsMs == null || fc.videoTimestampMs == null ||
                            kotlin.math.abs(tsMs - fc.videoTimestampMs) <= 1500L
                        tsOk && FaceEngine.boxIou(
                            bl, bt, br, bb,
                            fc.leftNorm, fc.topNorm, fc.rightNorm, fc.bottomNorm
                        ) >= FaceEngine.TRANSFER_IOU_THRESHOLD
                    }
                    if (matched.isEmpty()) continue

                    val pName = lb.optString("person_name", "").trim()
                    val pid = if (pName.isNotEmpty()) ensurePerson(pName) else null
                    val ignored = lb.optBoolean("is_ignored", false)
                    val src = lb.optInt("assignment_source", FaceEntity.SOURCE_AUTO).coerceAtLeast(FaceEntity.SOURCE_USER_CONFIRMED)
                    val blockedArr = lb.optJSONArray("blocked_person_names") ?: JSONArray()

                    for (fc in matched) {
                        if (ignored) {
                            faceDao.setFaceIgnored(fc.faceId, true)
                        } else if (pid != null) {
                            faceDao.updateFaceAssignment(fc.faceId, pid, src)
                        }
                        for (b in 0 until blockedArr.length()) {
                            val bName = blockedArr.optString(b, "").trim()
                            if (bName.isNotEmpty()) {
                                val bpid = ensurePerson(bName)
                                faceDao.insertNegativeConstraint(
                                    NegativeConstraintEntity(faceId = fc.faceId, blockedPersonId = bpid)
                                )
                            }
                        }
                        restoredLabels++
                    }
                }
                _statusBanner.value = "Restored $restoredPersons people & $restoredLabels labels"
            } catch (t: Throwable) {
                _statusBanner.value = "Import failed: ${t.message ?: t.javaClass.simpleName}"
            }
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

    fun observePeopleTogether(personIds: List<Long>): Flow<List<MediaEntity>> {
        val distinct = personIds.distinct()
        return settings.flatMapLatest { s ->
            personDao.observeMediaTogether(distinct, distinct.size, s.recognizerProfile.modelVersion)
        }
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
    fun setEnableSmartZoom(enabled: Boolean) = prefs.setEnableSmartZoom(enabled)
    fun setIncludeVideosInFaceScan(enabled: Boolean) {
        val wasEnabled = settings.value.includeVideosInFaceScan
        prefs.setIncludeVideosInFaceScan(enabled)
        if (enabled && !wasEnabled) {
            viewModelScope.launch { mediaDao.resetSkippedVideos() }
        }
    }
    fun setAlbumSortMode(mode: AlbumSortMode) = prefs.setAlbumSortMode(mode)
    fun setMinPhotosForUnnamed(count: Int) = prefs.setMinPhotosForUnnamed(count)
    fun setRequireCharging(requireCharging: Boolean) = prefs.setRequireCharging(requireCharging)
    fun setAutoScanNewPhotos(enabled: Boolean) = prefs.setAutoScanNewPhotos(enabled)
    fun setHideClutterInTimeline(hide: Boolean) = prefs.setHideClutterInTimeline(hide)
    fun setSkipClutterInFaceScan(skip: Boolean) {
        val wasSkipped = settings.value.skipClutterInFaceScan
        prefs.setSkipClutterInFaceScan(skip)
        if (!skip && wasSkipped) {
            viewModelScope.launch { mediaDao.resetSkippedClutter() }
        }
    }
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
            val mv = settings.value.recognizerProfile.modelVersion
            val face = faceDao.getFacesForMedia(mediaStoreId).firstOrNull {
                it.personId == personId && !it.isIgnored && it.modelVersion == mv
            }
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
            _canUndoMerge.value = clustering.hasMergeUndo()
            val suffix = if (res.autoPulledCount > 0) " (+${res.autoPulledCount} matching photos pulled)" else ""
            _statusBanner.value = "Merged ${res.mergedCount} clusters$suffix"
        }
    }

    fun undoLastMerge() {
        viewModelScope.launch {
            val modelVersion = settings.value.recognizerProfile.modelVersion
            val res = clustering.undoLastMerge(modelVersion)
            _canUndoMerge.value = clustering.hasMergeUndo()
            if (res != null) {
                _statusBanner.value = "Undid merge — restored ${res.first} people (${res.second} faces) & blocked re-merge"
                refreshDuplicateClusterPairs()
            } else {
                _statusBanner.value = "No recent merge to undo"
            }
        }
    }

    fun refreshDuplicateClusterPairs(minPhotos: Int = 5, minSim: Float = 0.55f) {
        if (_duplicatePairsLoading.value) return
        viewModelScope.launch {
            _duplicatePairsLoading.value = true
            try {
                val s = settings.value
                _duplicateClusterPairs.value = clustering.getDuplicateClusterPairs(
                    strictness = s.strictness,
                    modelVersion = s.recognizerProfile.modelVersion,
                    minPhotos = minPhotos,
                    minSim = minSim
                )
                _canUndoMerge.value = clustering.hasMergeUndo()
            } finally {
                _duplicatePairsLoading.value = false
            }
        }
    }

    fun bulkPairAction(merge: Boolean, pairs: List<Pair<Long, Long>>) {
        if (pairs.isEmpty()) return
        viewModelScope.launch {
            val s = settings.value
            val count = clustering.bulkPairAction(
                merge = merge,
                pairs = pairs,
                strictness = s.strictness,
                modelVersion = s.recognizerProfile.modelVersion
            )
            _canUndoMerge.value = clustering.hasMergeUndo()
            _statusBanner.value = if (merge) {
                "Merged $count duplicate group(s)"
            } else {
                "Blocked $count pair(s) as different people"
            }
            refreshDuplicateClusterPairs()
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
            val mv = s.recognizerProfile.modelVersion
            val facesToReject = mediaIds.flatMap { mid ->
                faceDao.getFacesForMedia(mid)
                    .filter { it.personId == personId && !it.isIgnored && it.modelVersion == mv }
                    .map { it.faceId }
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
            val mv = settings.value.recognizerProfile.modelVersion
            val faceIds = mediaIds.flatMap { mid ->
                faceDao.getFacesForMedia(mid)
                    .filter { it.personId == oldPersonId && !it.isIgnored && it.modelVersion == mv }
                    .map { it.faceId }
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
            _statusBanner.value = "Face box hidden"
        }
    }

    fun refreshSamePhotoDuplicates() {
        viewModelScope.launch {
            _samePhotoDuplicates.value = clustering.getSamePhotoDuplicates(settings.value.recognizerProfile.modelVersion)
        }
    }

    fun confirmSamePhotoItem(item: SamePhotoDuplicateItem) {
        viewModelScope.launch {
            clustering.confirmFaces(item.faceIds)
            _statusBanner.value = "Confirmed as same person (collage/mirror)"
            refreshSamePhotoDuplicates()
        }
    }

    fun splitSamePhotoItem(item: SamePhotoDuplicateItem) {
        viewModelScope.launch {
            val second = item.faceIds.getOrNull(1) ?: return@launch
            clustering.splitFacesToNewPerson(listOf(second), item.personId, null)
            _statusBanner.value = "Split into separate person & blocked"
            refreshSamePhotoDuplicates()
        }
    }

    fun refreshSmartPairQueue() {
        viewModelScope.launch {
            val s = settings.value
            _smartPairQueue.value = clustering.getSmartPairSuggestions(
                strictness = s.strictness,
                modelVersion = s.recognizerProfile.modelVersion
            )
        }
    }

    fun rejectSmartPair(personA: Long, personB: Long) {
        viewModelScope.launch {
            clustering.rejectClusterPair(personA, personB, settings.value.recognizerProfile.modelVersion)
            _smartPairQueue.value = _smartPairQueue.value.filterNot {
                (it.personA == personA && it.personB == personB) ||
                    (it.personA == personB && it.personB == personA)
            }
            _statusBanner.value = "Marked as different people"
        }
    }

    fun acceptSmartPair(personA: Long, personB: Long) {
        viewModelScope.launch {
            val s = settings.value
            val res = clustering.mergePersons(listOf(personB), personA, s.strictness, s.recognizerProfile.modelVersion)
            _canUndoMerge.value = clustering.hasMergeUndo()
            _smartPairQueue.value = _smartPairQueue.value.filterNot {
                it.personA == personB || it.personB == personB ||
                    (it.personA == personA && it.personB == personB)
            }
            val suffix = if (res.autoPulledCount > 0) " (+${res.autoPulledCount} pulled)" else ""
            _statusBanner.value = "Merged!$suffix"
        }
    }

    fun ignoreMediaFacesFromPerson(mediaIds: Set<Long>, personId: Long) {
        viewModelScope.launch {
            val mv = settings.value.recognizerProfile.modelVersion
            val faceIds = mediaIds.flatMap { mid ->
                faceDao.getFacesForMedia(mid)
                    .filter { it.personId == personId && !it.isIgnored && it.modelVersion == mv }
                    .map { it.faceId }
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

    fun copyMediaToAlbum(
        items: List<MediaEntity>,
        albumName: String,
        targetRelativePath: String? = null
    ) {
        viewModelScope.launch {
            var copiedCount = 0
            for (item in items) {
                if (mediaRepo.copyMediaToAlbum(item, albumName, targetRelativePath)) copiedCount++
            }
            if (copiedCount > 0) {
                mediaRepo.syncWithMediaStore()
                val unit = if (copiedCount == 1) "item" else "items"
                _statusBanner.value = "Copied $copiedCount $unit to $albumName"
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
                    val sig = PerceptualHash.computeThumbSignature(rgb)
                    hashed.add(
                        HashedPhoto(
                            mediaStoreId = media.mediaStoreId,
                            dHash = hash,
                            sharpness = sharpness,
                            dateTakenMs = media.dateTakenMs,
                            width = rgb.width,
                            height = rgb.height,
                            thumbRgb = sig?.first,
                            thumbUnit = sig?.second
                        )
                    )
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

    @Volatile
    private var cachedUniverseSnapshot: UniverseSnapshot? = null

    /**
     * Loads and caches normalized 512-D embeddings across Universe mode switches so switching
     * between Face Cosmos / Raw PCA / Raw Axes / Radar / Photo Cosmos never re-decodes Room BLOBs.
     */
    suspend fun loadUniverseSnapshot(forceRefresh: Boolean = false): UniverseSnapshot {
        val modelVersion = settings.value.recognizerProfile.modelVersion
        val existing = cachedUniverseSnapshot
        val faces = faceDao.getAllActiveFaces()
        val maxFid = faces.asSequence().filter { it.modelVersion == modelVersion && !it.isIgnored }.maxOfOrNull { it.faceId } ?: 0L
        val activeCnt = faces.count { it.modelVersion == modelVersion && !it.isIgnored && it.embedding != null }
        if (!forceRefresh && existing != null &&
            existing.modelVersion == modelVersion &&
            existing.faceCount == activeCnt &&
            existing.maxFaceId == maxFid
        ) {
            return existing.copy(
                personsById = personDao.getAllPersons().associateBy { it.personId },
                mediaById = mediaDao.getAllSnapshot().filterNot { it.isTrashed }.associateBy { it.mediaStoreId }
            )
        }
        val built = UniverseEngine.buildSnapshot(
            faces = faces,
            persons = personDao.getAllPersons(),
            mediaList = mediaDao.getAllSnapshot(),
            modelVersion = modelVersion
        )
        cachedUniverseSnapshot = built
        return built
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
