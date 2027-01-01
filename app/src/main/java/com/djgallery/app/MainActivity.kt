package com.djgallery.app

import android.Manifest
import android.app.Activity
import android.app.PendingIntent
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Collections
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.SnackbarResult
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import kotlinx.coroutines.withTimeoutOrNull
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.ui.GalleryViewModel
import com.djgallery.app.ui.components.SimilarWrongFacesDialog
import com.djgallery.app.ui.screens.AlbumDetailScreen
import com.djgallery.app.ui.screens.AlbumsScreen
import com.djgallery.app.ui.screens.CopyToAlbumDialog
import com.djgallery.app.ui.screens.PeopleScreen
import com.djgallery.app.ui.screens.PermissionGateScreen
import com.djgallery.app.ui.screens.PersonDetailScreen
import com.djgallery.app.ui.screens.PhotoEditorScreen
import com.djgallery.app.ui.screens.PicturesScreen
import com.djgallery.app.ui.screens.SearchScreen
import com.djgallery.app.ui.screens.SettingsBottomSheet
import com.djgallery.app.ui.screens.SmartCleanupScreen
import com.djgallery.app.ui.screens.UniverseScreen
import com.djgallery.app.ui.screens.ViewerScreen
import com.djgallery.app.ui.theme.DJGalleryTheme

class MainActivity : ComponentActivity() {
    private var openTabRequest = mutableStateOf<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        openTabRequest.value = intent?.getStringExtra(com.djgallery.app.ai.FaceScanForegroundService.EXTRA_OPEN_TAB)
        setContent {
            val viewModel: GalleryViewModel = viewModel()
            val settings by viewModel.settings.collectAsStateWithLifecycle()

            DJGalleryTheme(themeMode = settings.themeMode) {
                DJGalleryAppRoot(
                    viewModel = viewModel,
                    openTabRequest = openTabRequest.value,
                    onConsumeOpenTabRequest = { openTabRequest.value = null }
                )
            }
        }
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val tab = intent.getStringExtra(com.djgallery.app.ai.FaceScanForegroundService.EXTRA_OPEN_TAB)
        if (!tab.isNullOrBlank()) {
            openTabRequest.value = tab
        }
    }
}

private enum class MainTab(val label: String) {
    PICTURES("Pictures"),
    ALBUMS("Albums"),
    PEOPLE("People"),
    UNIVERSE("Universe")
}

private sealed interface AppOverlayRoute {
    val stateKey: String

    data class Album(val title: String, val kind: AlbumKind) : AppOverlayRoute {
        override val stateKey: String get() = "album_${kind.stateKey}"
    }
    data class Person(val personId: Long) : AppOverlayRoute {
        override val stateKey: String get() = "person_$personId"
    }
    data class Viewer(val mediaList: List<MediaEntity>, val initialId: Long) : AppOverlayRoute {
        override val stateKey: String get() = "viewer_$initialId"
    }
    data class Editor(val media: MediaEntity) : AppOverlayRoute {
        override val stateKey: String get() = "editor_${media.mediaStoreId}"
    }
    data object Search : AppOverlayRoute {
        override val stateKey: String get() = "search"
    }
    data object Cleanup : AppOverlayRoute {
        override val stateKey: String get() = "cleanup"
    }
}

private sealed interface AlbumKind {
    val stateKey: String

    data class Bucket(val bucketId: Long) : AlbumKind {
        override val stateKey: String get() = "bucket_$bucketId"
    }
    data class Together(val personIds: List<Long>) : AlbumKind {
        override val stateKey: String get() = "together_${personIds.sorted().joinToString("_")}"
    }
    data object Favorites : AlbumKind {
        override val stateKey: String get() = "favorites"
    }
    data object Videos : AlbumKind {
        override val stateKey: String get() = "videos"
    }
    data object NoFaces : AlbumKind {
        override val stateKey: String get() = "nofaces"
    }
    data object Trash : AlbumKind {
        override val stateKey: String get() = "trash"
    }
}

@Composable
private fun DJGalleryAppRoot(
    viewModel: GalleryViewModel,
    openTabRequest: String? = null,
    onConsumeOpenTabRequest: () -> Unit = {}
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val saveableStateHolder = rememberSaveableStateHolder()
    var permissionState by remember { mutableStateOf(checkMediaAccess(context)) }
    DisposableEffect(lifecycleOwner, context) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                val updated = checkMediaAccess(context)
                permissionState = updated
                if (updated == MediaAccessState.PARTIAL) {
                    viewModel.syncNow()
                }
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    var activeTab by rememberSaveable { mutableStateOf(MainTab.PICTURES) }
    var universeFullscreen by rememberSaveable { mutableStateOf(false) }
    var backStack by remember { mutableStateOf<List<AppOverlayRoute>>(emptyList()) }
    var showSettings by rememberSaveable { mutableStateOf(false) }
    var pendingCopyItems by remember { mutableStateOf<List<MediaEntity>?>(null) }

    fun popOverlay() {
        val popped = backStack.lastOrNull() ?: return
        backStack = backStack.dropLast(1)
        if (backStack.none { it.stateKey == popped.stateKey }) {
            saveableStateHolder.removeState(popped.stateKey)
        }
    }

    LaunchedEffect(openTabRequest) {
        if (openTabRequest == "PEOPLE") {
            backStack.forEach { saveableStateHolder.removeState(it.stateKey) }
            backStack = emptyList()
            universeFullscreen = false
            activeTab = MainTab.PEOPLE
            onConsumeOpenTabRequest()
        }
    }

    val snackbarHostState = remember { SnackbarHostState() }
    val statusBanner by viewModel.statusBanner.collectAsStateWithLifecycle()
    val pendingUndo by viewModel.pendingRejectionUndo.collectAsStateWithLifecycle()
    val canUndoMerge by viewModel.canUndoMerge.collectAsStateWithLifecycle()
    val similarPrompt by viewModel.similarWrongFacesPrompt.collectAsStateWithLifecycle()

    val exportBackupLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/json")
    ) { uri ->
        if (uri != null) {
            viewModel.exportCurationToUri(uri)
        }
    }
    val importBackupLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            viewModel.importCurationFromUri(uri)
        }
    }

    LaunchedEffect(statusBanner, similarPrompt != null) {
        val msg = statusBanner
        if (msg != null && similarPrompt == null) {
            val canUndoRemoval = pendingUndo != null && msg.startsWith("Removed")
            val canUndoMergeNow = canUndoMerge && msg.startsWith("Merged")
            val canUndo = canUndoRemoval || canUndoMergeNow
            val result = if (canUndo) {
                withTimeoutOrNull(5000L) {
                    snackbarHostState.showSnackbar(
                        message = msg,
                        actionLabel = "UNDO",
                        duration = SnackbarDuration.Indefinite
                    )
                }.also {
                    snackbarHostState.currentSnackbarData?.dismiss()
                }
            } else {
                snackbarHostState.showSnackbar(
                    message = msg,
                    duration = SnackbarDuration.Short
                )
            }
            viewModel.clearStatusBanner()
            if (result == SnackbarResult.ActionPerformed && canUndoRemoval) {
                viewModel.undoLastRejection()
            } else if (result == SnackbarResult.ActionPerformed && canUndoMergeNow) {
                viewModel.undoLastMerge()
            } else if (canUndoRemoval) {
                viewModel.clearRejectionUndo()
            }
        }
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestMultiplePermissions()
    ) {
        permissionState = checkMediaAccess(context)
        if (permissionState != MediaAccessState.DENIED) {
            viewModel.onMediaPermissionGranted()
        }
    }

    val intentSenderLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            viewModel.clearMediaSelection()
            viewModel.syncNow()
        } else {
            // Re-sync so nothing ever stays out of sync if user canceled OS dialog
            viewModel.syncNow()
        }
    }

    fun launchPendingIntent(pendingIntent: PendingIntent) {
        intentSenderLauncher.launch(IntentSenderRequest.Builder(pendingIntent.intentSender).build())
    }

    LaunchedEffect(permissionState) {
        if (permissionState != MediaAccessState.DENIED) {
            viewModel.onMediaPermissionGranted()
        }
    }

    if (permissionState == MediaAccessState.DENIED) {
        PermissionGateScreen(
            onGrantPermission = {
                permissionLauncher.launch(requiredMediaPermissions())
            }
        )
        return
    }

    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val allMedia by viewModel.allMedia.collectAsStateWithLifecycle()
    val timelineMedia by viewModel.timelineMedia.collectAsStateWithLifecycle()
    val clutterCount by viewModel.clutterCount.collectAsStateWithLifecycle()
    val favorites by viewModel.favorites.collectAsStateWithLifecycle()
    val videos by viewModel.videos.collectAsStateWithLifecycle()
    val noFaces by viewModel.noFaces.collectAsStateWithLifecycle()
    val trashed by viewModel.trashed.collectAsStateWithLifecycle()
    val albums by viewModel.albums.collectAsStateWithLifecycle()
    val people by viewModel.people.collectAsStateWithLifecycle()
    val singlePhotoPeople by viewModel.singlePhotoPeople.collectAsStateWithLifecycle()
    val allPersons by viewModel.allPersonsForPicker.collectAsStateWithLifecycle()
    val peopleSearch by viewModel.peopleSearch.collectAsStateWithLifecycle()
    val indexProgress by viewModel.indexProgress.collectAsStateWithLifecycle()
    val totalFaceCount by viewModel.totalFaceCount.collectAsStateWithLifecycle()
    val indexWorkState by viewModel.indexWorkState.collectAsStateWithLifecycle()
    val scanStatusMessage by viewModel.scanStatusMessage.collectAsStateWithLifecycle()
    val scanMetrics by viewModel.scanMetrics.collectAsStateWithLifecycle()
    val isIndexingRunning by viewModel.isIndexingRunning.collectAsStateWithLifecycle()
    val isReclustering by viewModel.isReclustering.collectAsStateWithLifecycle()
    val selectedMediaIds by viewModel.selectedMediaIds.collectAsStateWithLifecycle()
    val duplicateGroups by viewModel.duplicateGroups.collectAsStateWithLifecycle()
    val cleanupScanning by viewModel.cleanupScanning.collectAsStateWithLifecycle()
    val cleanupProgress by viewModel.cleanupProgress.collectAsStateWithLifecycle()

    val currentOverlay = backStack.lastOrNull()
    BackHandler(enabled = currentOverlay != null || selectedMediaIds.isNotEmpty() || universeFullscreen) {
        when {
            universeFullscreen -> universeFullscreen = false
            selectedMediaIds.isNotEmpty() -> viewModel.clearMediaSelection()
            currentOverlay != null -> popOverlay()
        }
    }

    fun shareItems(items: List<MediaEntity>) {
        if (items.isEmpty()) return
        try {
            val intent = viewModel.buildShareIntent(items)
            context.startActivity(android.content.Intent.createChooser(intent, "Share via"))
        } catch (t: Throwable) {
            viewModel.postBanner(
                if (items.size > 100) "Too many items to share at once — try smaller groups."
                else "No app available to share these items."
            )
        }
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        snackbarHost = {
            SnackbarHost(
                hostState = snackbarHostState,
                modifier = if (selectedMediaIds.isNotEmpty()) Modifier.padding(bottom = 84.dp) else Modifier
            )
        },
        bottomBar = {
            if (currentOverlay == null && !(activeTab == MainTab.UNIVERSE && universeFullscreen)) {
                NavigationBar(containerColor = MaterialTheme.colorScheme.surface) {
                    NavigationBarItem(
                        selected = activeTab == MainTab.PICTURES,
                        onClick = {
                            viewModel.clearMediaSelection()
                            universeFullscreen = false
                            activeTab = MainTab.PICTURES
                        },
                        icon = { Icon(Icons.Filled.PhotoLibrary, contentDescription = "Pictures") },
                        label = { Text("Pictures") }
                    )
                    NavigationBarItem(
                        selected = activeTab == MainTab.ALBUMS,
                        onClick = {
                            viewModel.clearMediaSelection()
                            universeFullscreen = false
                            activeTab = MainTab.ALBUMS
                        },
                        icon = { Icon(Icons.Filled.Collections, contentDescription = "Albums") },
                        label = { Text("Albums") }
                    )
                    NavigationBarItem(
                        selected = activeTab == MainTab.PEOPLE,
                        onClick = {
                            viewModel.clearMediaSelection()
                            universeFullscreen = false
                            activeTab = MainTab.PEOPLE
                        },
                        icon = { Icon(Icons.Filled.Face, contentDescription = "People") },
                        label = { Text("People") }
                    )
                    NavigationBarItem(
                        selected = activeTab == MainTab.UNIVERSE,
                        onClick = {
                            viewModel.clearMediaSelection()
                            activeTab = MainTab.UNIVERSE
                        },
                        icon = { Icon(Icons.Filled.AutoAwesome, contentDescription = "Universe") },
                        label = { Text("Universe") }
                    )
                }
            }
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(bottom = if (currentOverlay == null && !(activeTab == MainTab.UNIVERSE && universeFullscreen)) innerPadding.calculateBottomPadding() else 0.dp)
        ) {
            AnimatedContent(
                targetState = currentOverlay,
                transitionSpec = {
                    (fadeIn() + scaleIn(initialScale = 0.97f)).togetherWith(fadeOut())
                },
                label = "overlay_transition"
            ) { overlay ->
                val stateKey = overlay?.stateKey ?: "tab_${activeTab.name}"
                saveableStateHolder.SaveableStateProvider(stateKey) {
                    when (overlay) {
                    null -> {
                        when (activeTab) {
                            MainTab.PICTURES -> {
                                PicturesScreen(
                                    mediaList = timelineMedia,
                                    clutterCount = clutterCount,
                                    hideClutter = settings.hideClutterInTimeline,
                                    gridColumns = settings.gridColumns,
                                    selectedIds = selectedMediaIds,
                                    isPartialAccess = permissionState == MediaAccessState.PARTIAL,
                                    onGrantMoreAccess = {
                                        permissionLauncher.launch(requiredMediaPermissions())
                                    },
                                    onToggleHideClutter = {
                                        viewModel.setHideClutterInTimeline(!settings.hideClutterInTimeline)
                                    },
                                    onChangeColumns = viewModel::setGridColumns,
                                    onOpenSearch = { backStack = backStack + AppOverlayRoute.Search },
                                    onOpenSettings = { showSettings = true },
                                    onMediaClick = { item ->
                                        backStack = backStack + AppOverlayRoute.Viewer(timelineMedia, item.mediaStoreId)
                                    },
                                    onToggleSelect = { item -> viewModel.toggleMediaSelection(item.mediaStoreId) },
                                    onToggleDaySelection = viewModel::toggleDaySelection,
                                    onSelectAll = {
                                        viewModel.selectAll(timelineMedia.map { it.mediaStoreId })
                                    },
                                    onClearSelection = viewModel::clearMediaSelection,
                                    onFavoriteSelected = {
                                        val chosen = timelineMedia.filter { it.mediaStoreId in selectedMediaIds }
                                        viewModel.toggleFavorite(
                                            items = chosen,
                                            favorite = true,
                                            onPendingIntent = ::launchPendingIntent,
                                            onCompletedWithoutIntent = viewModel::clearMediaSelection
                                        )
                                    },
                                    onCopyToAlbumSelected = {
                                        pendingCopyItems = timelineMedia.filter { it.mediaStoreId in selectedMediaIds }
                                    },
                                    onShareSelected = {
                                        shareItems(timelineMedia.filter { it.mediaStoreId in selectedMediaIds })
                                    },
                                    onTrashSelected = {
                                        val chosen = timelineMedia.filter { it.mediaStoreId in selectedMediaIds }
                                        viewModel.requestTrash(
                                            items = chosen,
                                            trash = true,
                                            onPendingIntent = ::launchPendingIntent,
                                            onCompletedWithoutIntent = viewModel::clearMediaSelection
                                        )
                                    }
                                )
                            }

                            MainTab.ALBUMS -> {
                                AlbumsScreen(
                                    albums = albums,
                                    sortMode = settings.albumSortMode,
                                    favoritesCount = favorites.size,
                                    videosCount = videos.size,
                                    trashCount = trashed.size,
                                    noFacesCount = noFaces.size,
                                    onSortModeChange = viewModel::setAlbumSortMode,
                                    onOpenFavorites = {
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Album("Favorites", AlbumKind.Favorites)
                                    },
                                    onOpenVideos = {
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Album("Videos", AlbumKind.Videos)
                                    },
                                    onOpenTrash = {
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Album("Trash", AlbumKind.Trash)
                                    },
                                    onOpenNoFaces = {
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Album("No Faces", AlbumKind.NoFaces)
                                    },
                                    onOpenCleanup = {
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Cleanup
                                    },
                                    onOpenSearch = {
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Search
                                    },
                                    onOpenAlbum = { album ->
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Album(
                                            album.bucketName,
                                            AlbumKind.Bucket(album.bucketId)
                                        )
                                    },
                                    onOpenSettings = { showSettings = true }
                                )
                            }

                            MainTab.PEOPLE -> {
                                PeopleScreen(
                                    people = people,
                                    singlePhotoPeople = singlePhotoPeople,
                                    searchQuery = peopleSearch,
                                    indexProgress = indexProgress,
                                    totalFaceCount = totalFaceCount,
                                    workState = indexWorkState,
                                    scanStatusMessage = scanStatusMessage,
                                    scanMetrics = scanMetrics,
                                    isIndexingRunning = isIndexingRunning,
                                    isReclustering = isReclustering,
                                    settings = settings,
                                    onSearchChange = viewModel::setPeopleSearch,
                                    onStartScan = viewModel::startFaceScan,
                                    onPauseScan = viewModel::pauseFaceScan,
                                    onRecluster = viewModel::reclusterAll,
                                    onStrictnessChange = viewModel::setStrictness,
                                    onScanSpeedChange = viewModel::setScanSpeedMode,
                                    onRecognizerProfileChange = viewModel::setRecognizerProfile,
                                    onFlipTtaChange = viewModel::setEnableFlipTta,
                                    onIncludeVideosChange = viewModel::setIncludeVideosInFaceScan,
                                    onToggleMinPhotosFilter = viewModel::setMinPhotosForUnnamed,
                                    onPersonClick = { person ->
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Person(person.personId)
                                    },
                                    onMergePeople = viewModel::mergePersons,
                                    onOpenSettings = { showSettings = true },
                                    onShowTogether = { ids ->
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Album(
                                            "Photos Together",
                                            AlbumKind.Together(ids)
                                        )
                                    },
                                    samePhotoDuplicates = viewModel.samePhotoDuplicates.collectAsStateWithLifecycle().value,
                                    smartPairQueue = viewModel.smartPairQueue.collectAsStateWithLifecycle().value,
                                    onOpenSamePhotoReview = viewModel::refreshSamePhotoDuplicates,
                                    onConfirmSamePhoto = viewModel::confirmSamePhotoItem,
                                    onSplitSamePhoto = viewModel::splitSamePhotoItem,
                                    onOpenSmartPairReview = viewModel::refreshSmartPairQueue,
                                    onAcceptSmartPair = viewModel::acceptSmartPair,
                                    onRejectSmartPair = viewModel::rejectSmartPair,
                                    duplicateClusterPairs = viewModel.duplicateClusterPairs.collectAsStateWithLifecycle().value,
                                    duplicatePairsLoading = viewModel.duplicatePairsLoading.collectAsStateWithLifecycle().value,
                                    canUndoMerge = canUndoMerge,
                                    noFacesCount = noFaces.size,
                                    onOpenNoFaces = {
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Album("No Faces", AlbumKind.NoFaces)
                                    },
                                    onRetryZeroFaces = viewModel::retryZeroFaces,
                                    onOpenDuplicates = { viewModel.refreshDuplicateClusterPairs() },
                                    onBulkPairAction = viewModel::bulkPairAction,
                                    onUndoLastMerge = viewModel::undoLastMerge,
                                    onClearLastScanError = viewModel::clearLastScanError
                                )
                            }

                            MainTab.UNIVERSE -> {
                                UniverseScreen(
                                    viewModel = viewModel,
                                    isFullscreen = universeFullscreen,
                                    onToggleFullscreen = { universeFullscreen = !universeFullscreen },
                                    onOpenPerson = { pid ->
                                        universeFullscreen = false
                                        viewModel.clearMediaSelection()
                                        backStack = backStack + AppOverlayRoute.Person(pid)
                                    },
                                    onOpenMedia = { item ->
                                        universeFullscreen = false
                                        backStack = backStack + AppOverlayRoute.Viewer(allMedia, item.mediaStoreId)
                                    }
                                )
                            }
                        }
                    }

                    is AppOverlayRoute.Album -> {
                        val albumMedia = when (val kind = overlay.kind) {
                            is AlbumKind.Bucket -> {
                                val list by viewModel.observeAlbumMedia(kind.bucketId)
                                    .collectAsStateWithLifecycle(initialValue = emptyList())
                                list
                            }
                            is AlbumKind.Together -> {
                                val list by viewModel.observePeopleTogether(kind.personIds)
                                    .collectAsStateWithLifecycle(initialValue = emptyList())
                                list
                            }
                            AlbumKind.Favorites -> favorites
                            AlbumKind.Videos -> videos
                            AlbumKind.NoFaces -> noFaces
                            AlbumKind.Trash -> trashed
                        }
                        val isTrash = overlay.kind == AlbumKind.Trash
                        AlbumDetailScreen(
                            title = overlay.title,
                            isTrashCollection = isTrash,
                            mediaList = albumMedia,
                            gridColumns = settings.gridColumns,
                            selectedIds = selectedMediaIds,
                            onBack = {
                                viewModel.clearMediaSelection()
                                popOverlay()
                            },
                            onMediaClick = { item ->
                                backStack = backStack + AppOverlayRoute.Viewer(albumMedia, item.mediaStoreId)
                            },
                            onToggleSelect = { item -> viewModel.toggleMediaSelection(item.mediaStoreId) },
                            onToggleDaySelection = viewModel::toggleDaySelection,
                            onSelectAll = {
                                viewModel.selectAll(albumMedia.map { it.mediaStoreId })
                            },
                            onClearSelection = viewModel::clearMediaSelection,
                            onCopyToAlbumSelected = {
                                pendingCopyItems = albumMedia.filter { it.mediaStoreId in selectedMediaIds }
                            },
                            onShareSelected = {
                                shareItems(albumMedia.filter { it.mediaStoreId in selectedMediaIds })
                            },
                            onTrashSelected = {
                                val chosen = albumMedia.filter { it.mediaStoreId in selectedMediaIds }
                                viewModel.requestTrash(
                                    items = chosen,
                                    trash = true,
                                    onPendingIntent = ::launchPendingIntent,
                                    onCompletedWithoutIntent = viewModel::clearMediaSelection
                                )
                            },
                            onRestoreSelected = {
                                val chosen = albumMedia.filter { it.mediaStoreId in selectedMediaIds }
                                viewModel.requestTrash(
                                    items = chosen,
                                    trash = false,
                                    onPendingIntent = ::launchPendingIntent,
                                    onCompletedWithoutIntent = viewModel::clearMediaSelection
                                )
                            },
                            onDeleteForeverSelected = {
                                val chosen = albumMedia.filter { it.mediaStoreId in selectedMediaIds }
                                viewModel.requestPermanentDelete(
                                    items = chosen,
                                    onPendingIntent = ::launchPendingIntent,
                                    onCompletedWithoutIntent = viewModel::clearMediaSelection
                                )
                            }
                        )
                    }

                    is AppOverlayRoute.Person -> {
                        PersonDetailScreen(
                            personId = overlay.personId,
                            viewModel = viewModel,
                            onBack = {
                                viewModel.clearMediaSelection()
                                popOverlay()
                            },
                            onMediaClick = { list, item ->
                                backStack = backStack + AppOverlayRoute.Viewer(list, item.mediaStoreId)
                            },
                            onShareSelected = ::shareItems
                        )
                    }

                    is AppOverlayRoute.Viewer -> {
                        val liveList = remember(overlay.mediaList, allMedia, trashed) {
                            val activeIds = (allMedia + trashed).associateBy { it.mediaStoreId }
                            overlay.mediaList.mapNotNull { activeIds[it.mediaStoreId] }
                        }
                        ViewerScreen(
                            mediaList = liveList,
                            initialMediaId = overlay.initialId,
                            viewModel = viewModel,
                            onBack = { popOverlay() },
                            onOpenPerson = { pid ->
                                viewModel.clearMediaSelection()
                                backStack = backStack + AppOverlayRoute.Person(pid)
                            },
                            onEditClick = { item ->
                                backStack = backStack + AppOverlayRoute.Editor(item)
                            },
                            onFavoriteClick = { item ->
                                viewModel.toggleFavorite(listOf(item), !item.isFavorite, ::launchPendingIntent)
                            },
                            onShareClick = { item -> shareItems(listOf(item)) },
                            onCopyToAlbumClick = { item -> pendingCopyItems = listOf(item) },
                            onTrashClick = { item ->
                                viewModel.requestTrash(
                                    items = listOf(item),
                                    trash = true,
                                    onPendingIntent = ::launchPendingIntent,
                                    onCompletedWithoutIntent = {
                                        if (liveList.size <= 1) backStack = backStack.dropLast(1)
                                    }
                                )
                            }
                        )
                    }

                    is AppOverlayRoute.Editor -> {
                        PhotoEditorScreen(
                            media = overlay.media,
                            onSaved = { msg ->
                                viewModel.postBanner(msg)
                                viewModel.syncNow()
                            },
                            onBack = { popOverlay() }
                        )
                    }

                    AppOverlayRoute.Search -> {
                        SearchScreen(
                            allMedia = allMedia,
                            namedPeople = allPersons.filter { it.name != null },
                            gridColumns = settings.gridColumns,
                            onBack = { popOverlay() },
                            onOpenPerson = { pid ->
                                viewModel.clearMediaSelection()
                                backStack = backStack + AppOverlayRoute.Person(pid)
                            },
                            onMediaClick = { list, item ->
                                backStack = backStack + AppOverlayRoute.Viewer(list, item.mediaStoreId)
                            }
                        )
                    }

                    AppOverlayRoute.Cleanup -> {
                        SmartCleanupScreen(
                            allMedia = allMedia,
                            groups = duplicateGroups,
                            isScanning = cleanupScanning,
                            progress = cleanupProgress,
                            onStartScan = viewModel::startDuplicateScan,
                            onCancelScan = viewModel::cancelDuplicateScan,
                            onTrashItems = { items ->
                                viewModel.requestTrash(
                                    items = items,
                                    trash = true,
                                    onPendingIntent = ::launchPendingIntent,
                                    onCompletedWithoutIntent = viewModel::startDuplicateScan
                                )
                            },
                            onBack = { popOverlay() }
                        )
                    }
                }
                }
            }
        }
    }

    pendingCopyItems?.let { itemsToCopy ->
        val albumPathByName = remember(albums, allMedia) {
            val firstByBucket = allMedia.associateBy { it.bucketId }
            albums.associate { alb -> alb.bucketName to firstByBucket[alb.bucketId]?.relativePath }
        }
        CopyToAlbumDialog(
            albumNames = albums.map { it.bucketName },
            itemCount = itemsToCopy.size,
            onDismiss = { pendingCopyItems = null },
            onSelectAlbum = { albumName ->
                viewModel.copyMediaToAlbum(itemsToCopy, albumName, albumPathByName[albumName])
                pendingCopyItems = null
            }
        )
    }

    similarPrompt?.let { (rejectedPersonId, candidates) ->
        val personName = allPersons.firstOrNull { it.personId == rejectedPersonId }?.name ?: "this person"
        val mediaById = remember(allMedia) { allMedia.associateBy { it.mediaStoreId } }
        SimilarWrongFacesDialog(
            personName = personName,
            candidates = candidates,
            mediaById = mediaById,
            onRemoveSelected = { ids ->
                viewModel.rejectSimilarWrongFaces(ids, rejectedPersonId)
            },
            onDismiss = viewModel::dismissSimilarWrongFaces
        )
    }

    if (showSettings) {
        SettingsBottomSheet(
            settings = settings,
            onThemeChange = viewModel::setThemeMode,
            onStrictnessChange = viewModel::setStrictness,
            onScanSpeedChange = viewModel::setScanSpeedMode,
            onRecognizerProfileChange = viewModel::setRecognizerProfile,
            onFlipTtaChange = viewModel::setEnableFlipTta,
            onSmartZoomChange = viewModel::setEnableSmartZoom,
            onIncludeVideosChange = viewModel::setIncludeVideosInFaceScan,
            onAutoScanChange = viewModel::setAutoScanNewPhotos,
            onSkipClutterScanChange = viewModel::setSkipClutterInFaceScan,
            onRequireChargingChange = viewModel::setRequireCharging,
            onShowHiddenPeopleChange = viewModel::setShowHiddenPeople,
            onSyncMediaStore = viewModel::syncNow,
            onReclusterAll = viewModel::reclusterAll,
            onRescanAll = viewModel::resetAndRescanAll,
            onExportBackup = {
                val stamp = java.text.SimpleDateFormat("yyyyMMdd_HHmm", java.util.Locale.US).format(java.util.Date())
                exportBackupLauncher.launch("dj_gallery_backup_$stamp.json")
            },
            onImportBackup = {
                importBackupLauncher.launch(arrayOf("application/json"))
            },
            onDismiss = { showSettings = false }
        )
    }
}

private enum class MediaAccessState {
    DENIED,
    PARTIAL,
    FULL
}

private fun requiredMediaPermissions(): Array<String> {
    return when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE -> arrayOf(
            Manifest.permission.READ_MEDIA_IMAGES,
            Manifest.permission.READ_MEDIA_VIDEO,
            Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED,
            Manifest.permission.POST_NOTIFICATIONS
        )
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU -> arrayOf(
            Manifest.permission.READ_MEDIA_IMAGES,
            Manifest.permission.READ_MEDIA_VIDEO,
            Manifest.permission.POST_NOTIFICATIONS
        )
        else -> arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
    }
}

private fun checkMediaAccess(context: Context): MediaAccessState {
    return when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU -> {
            val hasImages = ContextCompat.checkSelfPermission(
                context, Manifest.permission.READ_MEDIA_IMAGES
            ) == PackageManager.PERMISSION_GRANTED
            val hasVideo = ContextCompat.checkSelfPermission(
                context, Manifest.permission.READ_MEDIA_VIDEO
            ) == PackageManager.PERMISSION_GRANTED
            val hasPartial = Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE &&
                ContextCompat.checkSelfPermission(
                    context, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED
                ) == PackageManager.PERMISSION_GRANTED

            when {
                hasImages && hasVideo -> MediaAccessState.FULL
                hasImages || hasVideo || hasPartial -> MediaAccessState.PARTIAL
                else -> MediaAccessState.DENIED
            }
        }
        else -> {
            val granted = ContextCompat.checkSelfPermission(
                context, Manifest.permission.READ_EXTERNAL_STORAGE
            ) == PackageManager.PERMISSION_GRANTED
            if (granted) MediaAccessState.FULL else MediaAccessState.DENIED
        }
    }
}
