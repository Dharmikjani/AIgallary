package com.djgallery.app.ui.screens

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items as lazyListItems
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.MergeType
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.PushPin
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.work.WorkInfo
import coil.compose.AsyncImage
import coil.request.ImageRequest
import com.djgallery.app.ai.DuplicateClusterPair
import com.djgallery.app.ai.SamePhotoDuplicateItem
import com.djgallery.app.ai.ScanMetrics
import com.djgallery.app.ai.SmartPairSuggestion
import com.djgallery.app.data.local.IndexProgressRow
import com.djgallery.app.data.local.PersonSummaryRow
import com.djgallery.app.data.prefs.GallerySettings
import com.djgallery.app.data.prefs.RecognizerProfile
import com.djgallery.app.data.prefs.ScanSpeedMode
import com.djgallery.app.data.prefs.StrictnessLevel
import com.djgallery.app.ui.components.FaceCropTransformation
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class)
@Composable
fun PeopleScreen(
    people: List<PersonSummaryRow>,
    singlePhotoPeople: List<PersonSummaryRow>,
    searchQuery: String,
    indexProgress: IndexProgressRow,
    totalFaceCount: Int,
    workState: WorkInfo.State?,
    scanStatusMessage: String?,
    scanMetrics: ScanMetrics,
    isIndexingRunning: Boolean,
    isReclustering: Boolean,
    settings: GallerySettings,
    onSearchChange: (String) -> Unit,
    onStartScan: () -> Unit,
    onPauseScan: () -> Unit,
    onRecluster: () -> Unit,
    onStrictnessChange: (StrictnessLevel) -> Unit,
    onScanSpeedChange: (ScanSpeedMode) -> Unit,
    onRecognizerProfileChange: (RecognizerProfile) -> Unit,
    onFlipTtaChange: (Boolean) -> Unit,
    onIncludeVideosChange: (Boolean) -> Unit,
    onToggleMinPhotosFilter: (Int) -> Unit,
    onPersonClick: (PersonSummaryRow) -> Unit,
    onMergePeople: (List<Long>, Long) -> Unit,
    onOpenSettings: () -> Unit,
    onShowTogether: (List<Long>) -> Unit = {},
    samePhotoDuplicates: List<SamePhotoDuplicateItem> = emptyList(),
    smartPairQueue: List<SmartPairSuggestion> = emptyList(),
    onOpenSamePhotoReview: () -> Unit = {},
    onConfirmSamePhoto: (SamePhotoDuplicateItem) -> Unit = {},
    onSplitSamePhoto: (SamePhotoDuplicateItem) -> Unit = {},
    onOpenSmartPairReview: () -> Unit = {},
    onAcceptSmartPair: (Long, Long) -> Unit = { _, _ -> },
    onRejectSmartPair: (Long, Long) -> Unit = { _, _ -> },
    duplicateClusterPairs: List<DuplicateClusterPair> = emptyList(),
    duplicatePairsLoading: Boolean = false,
    canUndoMerge: Boolean = false,
    noFacesCount: Int = 0,
    onOpenNoFaces: () -> Unit = {},
    onRetryZeroFaces: () -> Unit = {},
    onOpenDuplicates: () -> Unit = {},
    onBulkPairAction: (Boolean, List<Pair<Long, Long>>) -> Unit = { _, _ -> },
    onUndoLastMerge: () -> Unit = {},
    onClearLastScanError: () -> Unit = {}
) {
    var selectedPersonIds by remember { mutableStateOf<Set<Long>>(emptySet()) }
    var selectedPersonCache by remember { mutableStateOf<Map<Long, PersonSummaryRow>>(emptyMap()) }
    var showMergeTargetDialog by remember { mutableStateOf(false) }
    var showUnreviewedSheet by remember { mutableStateOf(false) }
    var showScanSetupDialog by remember { mutableStateOf(false) }
    var showSamePhotoSheet by remember { mutableStateOf(false) }
    var showSmartPairDialog by remember { mutableStateOf(false) }
    var showDuplicatesSheet by remember { mutableStateOf(false) }
    var skippedPairKeys by remember { mutableStateOf<Set<String>>(emptySet()) }
    val mergeMode = selectedPersonIds.isNotEmpty()
    val context = LocalContext.current

    BackHandler(enabled = mergeMode) {
        selectedPersonIds = emptySet()
        selectedPersonCache = emptyMap()
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        contentWindowInsets = WindowInsets(0),
        topBar = {
            if (mergeMode) {
                TopAppBar(
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.surface
                    ),
                    navigationIcon = {
                        IconButton(
                            onClick = {
                                selectedPersonIds = emptySet()
                                selectedPersonCache = emptyMap()
                            }
                        ) {
                            Icon(Icons.Filled.Close, contentDescription = "Cancel merge")
                        }
                    },
                    title = { Text("${selectedPersonIds.size} selected") }
                )
            } else {
                TopAppBar(
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.background
                    ),
                    title = {
                        Column {
                            Text(
                                text = "People",
                                style = MaterialTheme.typography.headlineMedium,
                                fontWeight = FontWeight.Bold
                            )
                            Text(
                                text = "${people.size} groups • 100% Offline",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    },
                    actions = {
                        IconButton(onClick = onOpenSettings) {
                            Icon(Icons.Filled.Settings, contentDescription = "Settings")
                        }
                    }
                )
            }
        }
    ) { padding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            LazyVerticalGrid(
                columns = GridCells.Fixed(3),
                contentPadding = PaddingValues(start = 14.dp, end = 14.dp, top = 6.dp, bottom = if (mergeMode) 92.dp else 16.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
                modifier = Modifier.fillMaxSize()
            ) {
                item(span = { GridItemSpan(3) }) {
                    OfflineAiStatusCard(
                        progress = indexProgress,
                        totalFaceCount = totalFaceCount,
                        singlePhotoCount = singlePhotoPeople.size,
                        workState = workState,
                        scanStatusMessage = scanStatusMessage,
                        scanMetrics = scanMetrics,
                        isRunning = isIndexingRunning,
                        isReclustering = isReclustering,
                        settings = settings,
                        onStartScan = { showScanSetupDialog = true },
                        onPauseScan = onPauseScan,
                        onRecluster = onRecluster,
                        onStrictnessChange = onStrictnessChange,
                        onScanSpeedChange = onScanSpeedChange,
                        onRecognizerProfileChange = onRecognizerProfileChange,
                        onFlipTtaChange = onFlipTtaChange,
                        onIncludeVideosChange = onIncludeVideosChange,
                        onToggleMinPhotosFilter = onToggleMinPhotosFilter,
                        onOpenUnreviewed = { showUnreviewedSheet = true },
                        onOpenSamePhoto = {
                            onOpenSamePhotoReview()
                            showSamePhotoSheet = true
                        },
                        onOpenSmartPair = {
                            skippedPairKeys = emptySet()
                            onOpenSmartPairReview()
                            showSmartPairDialog = true
                        },
                        noFacesCount = noFacesCount,
                        canUndoMerge = canUndoMerge,
                        onOpenDuplicates = {
                            onOpenDuplicates()
                            showDuplicatesSheet = true
                        },
                        onOpenNoFaces = onOpenNoFaces,
                        onRetryZeroFaces = onRetryZeroFaces,
                        onUndoLastMerge = onUndoLastMerge,
                        onClearLastScanError = onClearLastScanError
                    )
                }

                item(span = { GridItemSpan(3) }) {
                    OutlinedTextField(
                        value = searchQuery,
                        onValueChange = onSearchChange,
                        singleLine = true,
                        leadingIcon = { Icon(Icons.Filled.Search, contentDescription = null) },
                        trailingIcon = {
                            if (searchQuery.isNotEmpty()) {
                                IconButton(onClick = { onSearchChange("") }) {
                                    Icon(Icons.Filled.Close, contentDescription = "Clear")
                                }
                            }
                        },
                        placeholder = { Text("Search people...") },
                        shape = RoundedCornerShape(18.dp),
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                if (people.isEmpty()) {
                    item(span = { GridItemSpan(3) }) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 32.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Face,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(44.dp)
                            )
                            Text(
                                text = if (indexProgress.scannedImages == 0) {
                                    "Tap \"Scan\" above to group faces offline on your Galaxy M14 5G"
                                } else {
                                    "No people match current filter"
                                },
                                style = MaterialTheme.typography.bodyLarge,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                textAlign = TextAlign.Center
                            )
                        }
                    }
                } else {
                    items(people, key = { it.personId }) { person ->
                        PersonAvatarCard(
                            person = person,
                            selected = person.personId in selectedPersonIds,
                            onClick = {
                                if (mergeMode) {
                                    if (person.personId in selectedPersonIds) {
                                        selectedPersonIds = selectedPersonIds - person.personId
                                        selectedPersonCache = selectedPersonCache - person.personId
                                    } else {
                                        selectedPersonIds = selectedPersonIds + person.personId
                                        selectedPersonCache = selectedPersonCache + (person.personId to person)
                                    }
                                } else {
                                    onPersonClick(person)
                                }
                            },
                            onLongClick = {
                                selectedPersonIds = selectedPersonIds + person.personId
                                selectedPersonCache = selectedPersonCache + (person.personId to person)
                            }
                        )
                    }
                }
            }

            if (mergeMode && selectedPersonIds.size >= 2) {
                Surface(
                    tonalElevation = 6.dp,
                    shadowElevation = 8.dp,
                    shape = RoundedCornerShape(22.dp),
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(bottom = 14.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp)
                    ) {
                        Text(
                            text = "${selectedPersonIds.size} selected",
                            color = Color.White,
                            style = MaterialTheme.typography.labelMedium
                        )
                        TextButton(
                            onClick = {
                                val ids = selectedPersonIds.toList()
                                selectedPersonIds = emptySet()
                                selectedPersonCache = emptyMap()
                                onShowTogether(ids)
                            }
                        ) {
                            Text("Together", color = Color.White, fontWeight = FontWeight.SemiBold)
                        }
                        TextButton(
                            onClick = {
                                val liveById = people.associateBy { it.personId }
                                selectedPersonCache = selectedPersonIds.mapNotNull { id ->
                                    (liveById[id] ?: selectedPersonCache[id])?.let { id to it }
                                }.toMap()
                                showMergeTargetDialog = true
                            }
                        ) {
                            Icon(Icons.AutoMirrored.Filled.MergeType, contentDescription = null, tint = Color.White)
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("Merge", color = Color.White, fontWeight = FontWeight.Bold)
                        }
                    }
                }
            }
        }
    }

    androidx.compose.runtime.LaunchedEffect(showMergeTargetDialog, selectedPersonIds, people) {
        if (showMergeTargetDialog) {
            val chosen = selectedPersonIds.mapNotNull { id ->
                people.firstOrNull { it.personId == id } ?: selectedPersonCache[id]
            }
            if (chosen.size < 2) {
                showMergeTargetDialog = false
            }
        }
    }

    if (showMergeTargetDialog) {
        val chosen = selectedPersonIds.mapNotNull { id ->
            people.firstOrNull { it.personId == id } ?: selectedPersonCache[id]
        }
        if (chosen.size >= 2) {
            MergeTargetDialog(
                candidates = chosen,
                onDismiss = { showMergeTargetDialog = false },
                onConfirm = { targetId ->
                    val sources = chosen.map { it.personId }.filter { it != targetId }
                    showMergeTargetDialog = false
                    selectedPersonIds = emptySet()
                    selectedPersonCache = emptyMap()
                    onMergePeople(sources, targetId)
                }
            )
        }
    }

    if (showScanSetupDialog) {
        ScanSetupDialog(
            initialSettings = settings,
            onDismiss = { showScanSetupDialog = false },
            onConfirmStart = { detector, recognizer, flipTta, includeVideos ->
                showScanSetupDialog = false
                onScanSpeedChange(detector)
                onRecognizerProfileChange(recognizer)
                onFlipTtaChange(flipTta)
                onIncludeVideosChange(includeVideos)
                onStartScan()
            }
        )
    }

    if (showSamePhotoSheet) {
        ModalBottomSheet(onDismissRequest = { showSamePhotoSheet = false }) {
            Column(
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp)
                    .padding(bottom = 24.dp)
            ) {
                Text("Same-Photo Duplicate People", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                Text(
                    text = if (samePhotoDuplicates.isEmpty()) "No same-photo duplicates found!"
                    else if (samePhotoDuplicates.size > 20) "Showing 20 of ${samePhotoDuplicates.size} photo(s) with 2+ faces grouped as the same person."
                    else "${samePhotoDuplicates.size} photo(s) have 2+ faces grouped as the same person.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                samePhotoDuplicates.take(20).forEach { item ->
                    Surface(
                        shape = RoundedCornerShape(14.dp),
                        tonalElevation = 2.dp,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.padding(12.dp)
                        ) {
                            Text(
                                text = "${item.personName} • ${(item.minSimilarity * 100).toInt()}% • ${if (item.likelyCollage) "Collage/Mirror likely" else "Likely wrong merge"}",
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(item.displayName, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                OutlinedButton(onClick = { onConfirmSamePhoto(item) }, modifier = Modifier.weight(1f)) {
                                    Text("Same (Keep)")
                                }
                                Button(onClick = { onSplitSamePhoto(item) }, modifier = Modifier.weight(1f)) {
                                    Text("Split & Block")
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (showSmartPairDialog) {
        val current = smartPairQueue.firstOrNull { "${it.personA}_${it.personB}" !in skippedPairKeys }
        AlertDialog(
            onDismissRequest = { showSmartPairDialog = false },
            title = { Text("Are these the same person?") },
            text = {
                if (current == null) {
                    Text("No more high-impact borderline pairs right now!")
                } else {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = "${(current.similarity * 100).toInt()}% match",
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.primary
                        )
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                modifier = Modifier.weight(1f)
                            ) {
                                AsyncImage(
                                    model = ImageRequest.Builder(context)
                                        .data(current.coverUriA)
                                        .size(220)
                                        .build(),
                                    contentDescription = current.nameA,
                                    contentScale = ContentScale.Crop,
                                    modifier = Modifier.size(84.dp).clip(CircleShape)
                                )
                                Text(current.nameA, fontWeight = FontWeight.SemiBold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                Text("${current.countA} faces", style = MaterialTheme.typography.labelSmall)
                            }
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                modifier = Modifier.weight(1f)
                            ) {
                                AsyncImage(
                                    model = ImageRequest.Builder(context)
                                        .data(current.coverUriB)
                                        .size(220)
                                        .build(),
                                    contentDescription = current.nameB,
                                    contentScale = ContentScale.Crop,
                                    modifier = Modifier.size(84.dp).clip(CircleShape)
                                )
                                Text(current.nameB, fontWeight = FontWeight.SemiBold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                Text("${current.countB} faces", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }
                }
            },
            confirmButton = {
                if (current != null) {
                    Button(onClick = { onAcceptSmartPair(current.personA, current.personB) }) {
                        Text("Yes, Same")
                    }
                } else {
                    Button(onClick = {
                        skippedPairKeys = emptySet()
                        showSmartPairDialog = false
                    }) { Text("Done") }
                }
            },
            dismissButton = {
                if (current != null) {
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        TextButton(onClick = { onRejectSmartPair(current.personA, current.personB) }) {
                            Text("Different")
                        }
                        TextButton(onClick = {
                            skippedPairKeys = skippedPairKeys + "${current.personA}_${current.personB}"
                        }) {
                            Text("Skip")
                        }
                    }
                }
            }
        )
    }

    if (showDuplicatesSheet) {
        DuplicatePeopleSheet(
            pairs = duplicateClusterPairs,
            isLoading = duplicatePairsLoading,
            canUndoMerge = canUndoMerge,
            onBulkAction = onBulkPairAction,
            onUndoLastMerge = onUndoLastMerge,
            onRefresh = onOpenDuplicates,
            onDismiss = { showDuplicatesSheet = false }
        )
    }

    if (showUnreviewedSheet) {
        ModalBottomSheet(onDismissRequest = { showUnreviewedSheet = false }) {
            Column(
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp)
                    .padding(bottom = 24.dp)
            ) {
                Text(
                    text = "1-Photo / Unreviewed Faces (${singlePhotoPeople.size})",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = "Tap any face to open, rename, or merge with an existing person.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                if (singlePhotoPeople.isEmpty()) {
                    Text(
                        text = "No single-photo unnamed faces yet.",
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.padding(vertical = 20.dp)
                    )
                } else {
                    LazyVerticalGrid(
                        columns = GridCells.Fixed(4),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(320.dp)
                    ) {
                        items(singlePhotoPeople, key = { it.personId }) { p ->
                            Box(
                                modifier = Modifier
                                    .aspectRatio(1f)
                                    .clip(CircleShape)
                                    .background(MaterialTheme.colorScheme.surfaceVariant)
                                    .clickable {
                                        showUnreviewedSheet = false
                                        onPersonClick(p)
                                    }
                            ) {
                                if (p.coverUri != null) {
                                    val crop = remember(
                                        p.coverUri,
                                        p.coverLeftNorm,
                                        p.coverTopNorm,
                                        p.coverRightNorm,
                                        p.coverBottomNorm
                                    ) {
                                        val l = p.coverLeftNorm
                                        val t = p.coverTopNorm
                                        val r = p.coverRightNorm
                                        val b = p.coverBottomNorm
                                        if (l != null && t != null && r != null && b != null) {
                                            listOf(FaceCropTransformation(l, t, r, b))
                                        } else emptyList()
                                    }
                                    AsyncImage(
                                        model = ImageRequest.Builder(context)
                                            .data(p.coverUri)
                                            .size(220)
                                            .transformations(crop)
                                            .build(),
                                        contentDescription = "Face",
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier.fillMaxSize()
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun PersonAvatarCard(
    person: PersonSummaryRow,
    selected: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit
) {
    val context = LocalContext.current
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier
            .fillMaxWidth()
            .combinedClickable(onClick = onClick, onLongClick = onLongClick)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(1f)
                .clip(CircleShape)
                .background(MaterialTheme.colorScheme.surfaceVariant)
                .then(
                    if (selected) Modifier.border(3.dp, MaterialTheme.colorScheme.primary, CircleShape)
                    else Modifier
                )
        ) {
            if (person.coverUri != null) {
                val crop = remember(
                    person.coverUri,
                    person.coverLeftNorm,
                    person.coverTopNorm,
                    person.coverRightNorm,
                    person.coverBottomNorm
                ) {
                    val l = person.coverLeftNorm
                    val t = person.coverTopNorm
                    val r = person.coverRightNorm
                    val b = person.coverBottomNorm
                    if (l != null && t != null && r != null && b != null) {
                        listOf(FaceCropTransformation(l, t, r, b))
                    } else {
                        emptyList()
                    }
                }
                AsyncImage(
                    model = ImageRequest.Builder(context)
                        .data(person.coverUri)
                        .size(320)
                        .transformations(crop)
                        .build(),
                    contentDescription = person.name ?: "Person",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize()
                )
            }

            if (person.isPinned && !selected) {
                Box(
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(6.dp)
                        .size(22.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primary)
                ) {
                    Icon(
                        imageVector = Icons.Filled.PushPin,
                        contentDescription = "Pinned",
                        tint = Color.White,
                        modifier = Modifier
                            .align(Alignment.Center)
                            .size(13.dp)
                    )
                }
            }

            if (selected) {
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(6.dp)
                        .size(24.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primary)
                ) {
                    Icon(
                        Icons.Filled.Check,
                        contentDescription = "Selected",
                        tint = Color.White,
                        modifier = Modifier.size(15.dp)
                    )
                }
            }
        }
        Spacer(modifier = Modifier.height(6.dp))
        Text(
            text = person.name ?: "Unnamed",
            style = MaterialTheme.typography.titleMedium,
            fontWeight = if (person.name != null) FontWeight.SemiBold else FontWeight.Normal,
            color = if (person.name != null) {
                MaterialTheme.colorScheme.onBackground
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
        Text(
            text = "${person.photoCount} photos",
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun OfflineAiStatusCard(
    progress: IndexProgressRow,
    totalFaceCount: Int,
    singlePhotoCount: Int,
    workState: WorkInfo.State?,
    scanStatusMessage: String?,
    scanMetrics: ScanMetrics,
    isRunning: Boolean,
    isReclustering: Boolean,
    settings: GallerySettings,
    onStartScan: () -> Unit,
    onPauseScan: () -> Unit,
    onRecluster: () -> Unit,
    onStrictnessChange: (StrictnessLevel) -> Unit,
    onScanSpeedChange: (ScanSpeedMode) -> Unit,
    onRecognizerProfileChange: (RecognizerProfile) -> Unit,
    onFlipTtaChange: (Boolean) -> Unit,
    onIncludeVideosChange: (Boolean) -> Unit,
    onToggleMinPhotosFilter: (Int) -> Unit,
    onOpenUnreviewed: () -> Unit,
    onOpenSamePhoto: () -> Unit,
    onOpenSmartPair: () -> Unit,
    noFacesCount: Int = 0,
    canUndoMerge: Boolean = false,
    onOpenDuplicates: () -> Unit = {},
    onOpenNoFaces: () -> Unit = {},
    onRetryZeroFaces: () -> Unit = {},
    onUndoLastMerge: () -> Unit = {},
    onClearLastScanError: () -> Unit = {}
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = RoundedCornerShape(22.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            verticalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.padding(16.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                    Text(
                        text = "Offline Face Engine",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold
                    )
                    val speedSuffix = if (isRunning && scanMetrics.photosPerSec > 0.05f) {
                        val rate = String.format(Locale.US, "%.1f/s", scanMetrics.photosPerSec)
                        if (scanMetrics.etaText != null) " • $rate • ${scanMetrics.etaText}" else " • $rate"
                    } else ""
                    val statusLine = when {
                        progress.totalImages == 0 -> "Waiting for photos"
                        !scanStatusMessage.isNullOrBlank() && isRunning ->
                            "$scanStatusMessage (${progress.scannedImages}/${progress.totalImages})$speedSuffix"
                        progress.pendingImages == 0 ->
                            "All ${progress.totalImages} photos checked • $totalFaceCount faces"
                        workState == WorkInfo.State.ENQUEUED && settings.requireCharging ->
                            "Queued (${progress.scannedImages}/${progress.totalImages}) • plug in charger"
                        else ->
                            "Indexed ${progress.scannedImages} of ${progress.totalImages} • $totalFaceCount faces"
                    }
                    Text(
                        text = statusLine,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    val err = settings.lastScanError
                    if (!err.isNullOrBlank()) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = err,
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.error,
                                modifier = Modifier.weight(1f)
                            )
                            IconButton(
                                onClick = onClearLastScanError,
                                modifier = Modifier.size(32.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Filled.Close,
                                    contentDescription = "Dismiss error",
                                    tint = MaterialTheme.colorScheme.error,
                                    modifier = Modifier.size(16.dp)
                                )
                            }
                        }
                    } else if (progress.errorImages > 0) {
                        Text(
                            text = "${progress.errorImages} unreadable files skipped",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }

                if (isRunning) {
                    OutlinedButton(onClick = onPauseScan, shape = RoundedCornerShape(14.dp)) {
                        Icon(Icons.Filled.Pause, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("Pause")
                    }
                } else {
                    Button(
                        onClick = onStartScan,
                        enabled = progress.pendingImages > 0,
                        shape = RoundedCornerShape(14.dp)
                    ) {
                        Icon(Icons.Filled.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text(if (progress.pendingImages == 0) "Synced" else "Scan")
                    }
                }
            }

            if (progress.totalImages > 0 && (isRunning || progress.pendingImages > 0)) {
                val fraction = (progress.scannedImages.toFloat() / progress.totalImages).coerceIn(0f, 1f)
                LinearProgressIndicator(
                    progress = { fraction },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .clip(RoundedCornerShape(3.dp))
                )
            }

            // Live scan diagnostics strip (active model, real battery temp, clutter/dup savings)
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                val profileLabel = buildString {
                    append(if (settings.scanSpeedMode == ScanSpeedMode.BALANCED) "2.5G" else "10G")
                    append(" • ")
                    append(if (settings.recognizerProfile == RecognizerProfile.FAST_MBF) "Fast MBF" else "AdaFace")
                    append(" (v${settings.recognizerProfile.modelVersion})")
                    if (settings.enableSmartZoom) append(" • Zoom")
                }
                StatPill(text = profileLabel)

                if (isRunning && scanMetrics.batteryTempC != null) {
                    val tempC = scanMetrics.batteryTempC
                    val isWarm = tempC >= 42f
                    StatPill(
                        text = String.format(Locale.US, "Battery %.1f°C / 45°C", tempC),
                        isAlert = isWarm
                    )
                }
                if (isRunning && scanMetrics.skippedClutterCount > 0) {
                    StatPill(text = "${scanMetrics.skippedClutterCount} clutter skipped")
                }
                if (isRunning && scanMetrics.exactDupsClonedCount > 0) {
                    StatPill(text = "${scanMetrics.exactDupsClonedCount} dups reused")
                }
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier
                        .weight(1f)
                        .horizontalScroll(rememberScrollState())
                ) {
                    StrictnessLevel.entries.forEach { level ->
                        FilterChip(
                            selected = settings.strictness == level,
                            onClick = { onStrictnessChange(level) },
                            label = { Text(level.label) }
                        )
                    }
                }
                IconButton(onClick = onRecluster, enabled = !isReclustering) {
                    if (isReclustering) {
                        CircularProgressIndicator(
                            strokeWidth = 2.dp,
                            modifier = Modifier.size(20.dp)
                        )
                    } else {
                        Icon(Icons.Filled.Refresh, contentDescription = "Re-cluster with selected strictness")
                    }
                }
            }

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                ScanSpeedMode.entries.forEach { mode ->
                    FilterChip(
                        selected = settings.scanSpeedMode == mode,
                        onClick = { onScanSpeedChange(mode) },
                        label = { Text(mode.label) }
                    )
                }
                RecognizerProfile.entries.forEach { profile ->
                    FilterChip(
                        selected = settings.recognizerProfile == profile,
                        onClick = { onRecognizerProfileChange(profile) },
                        label = {
                            Text(if (profile == RecognizerProfile.EXTREME_ADAFACE) "AdaFace" else "Fast MBF")
                        }
                    )
                }
                FilterChip(
                    selected = settings.enableFlipTta,
                    onClick = { onFlipTtaChange(!settings.enableFlipTta) },
                    label = { Text("Mirror Check") }
                )
                FilterChip(
                    selected = settings.includeVideosInFaceScan,
                    onClick = { onIncludeVideosChange(!settings.includeVideosInFaceScan) },
                    label = { Text("Videos") }
                )
                FilterChip(
                    selected = settings.minPhotosForUnnamed >= 2,
                    onClick = {
                        onToggleMinPhotosFilter(if (settings.minPhotosForUnnamed >= 2) 1 else 2)
                    },
                    label = { Text("Hide 1-photo") }
                )
                if (singlePhotoCount > 0) {
                    FilterChip(
                        selected = false,
                        onClick = onOpenUnreviewed,
                        label = { Text("Review ($singlePhotoCount)") }
                    )
                }
                FilterChip(
                    selected = false,
                    onClick = onOpenSamePhoto,
                    label = { Text("Same-photo") }
                )
                FilterChip(
                    selected = false,
                    onClick = onOpenSmartPair,
                    label = { Text("Smart Review") }
                )
                FilterChip(
                    selected = false,
                    onClick = onOpenDuplicates,
                    label = { Text("Duplicates") }
                )
                if (noFacesCount > 0) {
                    FilterChip(
                        selected = false,
                        onClick = onOpenNoFaces,
                        label = { Text("No Faces ($noFacesCount)") }
                    )
                    if (!isRunning) {
                        FilterChip(
                            selected = false,
                            onClick = onRetryZeroFaces,
                            label = { Text("Retry 0-face (10G)") }
                        )
                    }
                }
                if (canUndoMerge) {
                    FilterChip(
                        selected = true,
                        onClick = onUndoLastMerge,
                        label = { Text("Undo Merge") }
                    )
                }
            }

            Text(
                text = "Long-press people to merge • ${settings.recognizerProfile.description} • v${settings.recognizerProfile.modelVersion}",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}

@Composable
private fun StatPill(
    text: String,
    isAlert: Boolean = false
) {
    Surface(
        shape = RoundedCornerShape(50),
        color = if (isAlert) {
            MaterialTheme.colorScheme.errorContainer
        } else {
            MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.85f)
        }
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            fontWeight = FontWeight.Medium,
            color = if (isAlert) {
                MaterialTheme.colorScheme.onErrorContainer
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ScanSetupDialog(
    initialSettings: GallerySettings,
    onDismiss: () -> Unit,
    onConfirmStart: (ScanSpeedMode, RecognizerProfile, Boolean, Boolean) -> Unit
) {
    var selectedDetector by remember(initialSettings) { mutableStateOf(initialSettings.scanSpeedMode) }
    var selectedRecognizer by remember(initialSettings) { mutableStateOf(initialSettings.recognizerProfile) }
    var flipTta by remember(initialSettings) { mutableStateOf(initialSettings.enableFlipTta) }
    var includeVideos by remember(initialSettings) { mutableStateOf(initialSettings.includeVideosInFaceScan) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Choose Face Scan Settings") },
        text = {
            Column(
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.verticalScroll(rememberScrollState())
            ) {
                Text(
                    text = "Each recognizer keeps an isolated vector space so embeddings never mix.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )

                Text("Recognizer (Speed vs Accuracy)", style = MaterialTheme.typography.labelLarge)
                RecognizerProfile.entries.forEach { profile ->
                    val selected = selectedRecognizer == profile
                    Surface(
                        shape = RoundedCornerShape(12.dp),
                        tonalElevation = if (selected) 4.dp else 0.dp,
                        color = if (selected) MaterialTheme.colorScheme.primaryContainer
                        else MaterialTheme.colorScheme.surfaceVariant,
                        modifier = Modifier
                            .fillMaxWidth()
                            .border(
                                width = if (selected) 1.5.dp else 0.5.dp,
                                color = if (selected) MaterialTheme.colorScheme.primary
                                else MaterialTheme.colorScheme.outlineVariant,
                                shape = RoundedCornerShape(12.dp)
                            )
                            .clickable { selectedRecognizer = profile }
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp)
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = if (profile == RecognizerProfile.FAST_MBF) "Fast — w600k_mbf (v3)" else "Max Accuracy — AdaFace (v2)",
                                    style = MaterialTheme.typography.bodyMedium,
                                    fontWeight = FontWeight.SemiBold
                                )
                                Text(
                                    text = if (profile == RecognizerProfile.FAST_MBF)
                                        "Recommended • Much faster on phone, strong everyday accuracy"
                                    else
                                        "Very slow • Best for dark, blurry & tough side angles",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            if (selected) {
                                Icon(Icons.Filled.Check, contentDescription = null, modifier = Modifier.size(18.dp))
                            }
                        }
                    }
                }

                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    ScanSpeedMode.entries.forEach { mode ->
                        FilterChip(
                            selected = selectedDetector == mode,
                            onClick = { selectedDetector = mode },
                            label = { Text(if (mode == ScanSpeedMode.EXTREME) "Max Finder (10G)" else "Fast Finder (2.5G)") }
                        )
                    }
                    FilterChip(
                        selected = flipTta,
                        onClick = { flipTta = !flipTta },
                        label = { Text("Mirror Check") }
                    )
                }
                Text(
                    text = if (selectedRecognizer == RecognizerProfile.FAST_MBF) {
                        "Mirror Check improves side/dim faces (smart-skips clear front shots on Fast Matcher)."
                    } else {
                        "Mirror Check doubles work on AdaFace for maximum accuracy."
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )

                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                        Text("Include videos in scan", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                        Text(
                            text = "Off by default • samples up to 6 keyframes/video with seek chips",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Switch(checked = includeVideos, onCheckedChange = { includeVideos = it })
                }
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    onConfirmStart(selectedDetector, selectedRecognizer, flipTta, includeVideos)
                }
            ) {
                Icon(Icons.Filled.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(modifier = Modifier.width(4.dp))
                Text("Start Scan")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        }
    )
}

@Composable
private fun MergeTargetDialog(
    candidates: List<PersonSummaryRow>,
    onDismiss: () -> Unit,
    onConfirm: (Long) -> Unit
) {
    val defaultId = remember(candidates) {
        (candidates.firstOrNull { it.name != null } ?: candidates.first()).personId
    }
    var selectedTargetId by remember(candidates) { mutableStateOf(defaultId) }
    val context = LocalContext.current

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Keep which person?") },
        text = {
            Column(
                verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
            ) {
                Text(
                    text = "Choose which profile name & cover to keep. All other selected groups will merge into it.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                candidates.forEach { person ->
                    val isSelected = person.personId == selectedTargetId
                    Surface(
                        shape = RoundedCornerShape(12.dp),
                        tonalElevation = if (isSelected) 4.dp else 0.dp,
                        color = if (isSelected) MaterialTheme.colorScheme.primaryContainer
                        else MaterialTheme.colorScheme.surfaceVariant,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { selectedTargetId = person.personId }
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp)
                        ) {
                            RadioButton(
                                selected = isSelected,
                                onClick = { selectedTargetId = person.personId }
                            )
                            Box(
                                modifier = Modifier
                                    .size(40.dp)
                                    .clip(CircleShape)
                                    .background(MaterialTheme.colorScheme.surface)
                            ) {
                                if (person.coverUri != null) {
                                    val crop = remember(
                                        person.coverUri,
                                        person.coverLeftNorm,
                                        person.coverTopNorm,
                                        person.coverRightNorm,
                                        person.coverBottomNorm
                                    ) {
                                        val l = person.coverLeftNorm
                                        val t = person.coverTopNorm
                                        val r = person.coverRightNorm
                                        val b = person.coverBottomNorm
                                        if (l != null && t != null && r != null && b != null) {
                                            listOf(FaceCropTransformation(l, t, r, b))
                                        } else emptyList()
                                    }
                                    AsyncImage(
                                        model = ImageRequest.Builder(context)
                                            .data(person.coverUri)
                                            .size(160)
                                            .transformations(crop)
                                            .build(),
                                        contentDescription = person.name ?: "Person",
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier.fillMaxSize()
                                    )
                                }
                            }
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = person.name ?: "Unnamed #${person.personId}",
                                    style = MaterialTheme.typography.bodyMedium,
                                    fontWeight = FontWeight.SemiBold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Text(
                                    text = "${person.photoCount} photos",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                }
            }
        },
        confirmButton = {
            Button(onClick = { onConfirm(selectedTargetId) }) {
                Text("Merge into selected")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        }
    )
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun DuplicatePeopleSheet(
    pairs: List<DuplicateClusterPair>,
    isLoading: Boolean,
    canUndoMerge: Boolean,
    onBulkAction: (Boolean, List<Pair<Long, Long>>) -> Unit,
    onUndoLastMerge: () -> Unit,
    onRefresh: () -> Unit,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    var minSimFilter by remember { mutableStateOf(0.70f) }
    var selectedKeys by remember { mutableStateOf<Set<String>>(emptySet()) }

    val filtered = remember(pairs, minSimFilter) {
        pairs.filter { it.similarity >= minSimFilter }
    }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            verticalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 24.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    text = "Duplicate People (${filtered.size})",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold
                )
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    if (canUndoMerge) {
                        TextButton(onClick = onUndoLastMerge) {
                            Text("Undo Merge")
                        }
                    }
                    IconButton(onClick = onRefresh, enabled = !isLoading) {
                        Icon(Icons.Filled.Refresh, contentDescription = "Refresh duplicates")
                    }
                }
            }

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                listOf(0.90f to "90%+", 0.70f to "70%+", 0.55f to "55%+").forEach { (thr, label) ->
                    FilterChip(
                        selected = minSimFilter == thr,
                        onClick = {
                            minSimFilter = thr
                            selectedKeys = emptySet()
                        },
                        label = { Text(label) }
                    )
                }
                if (filtered.isNotEmpty()) {
                    val allKeys = filtered.map { "${it.personA}_${it.personB}" }.toSet()
                    val allSelected = allKeys.all { it in selectedKeys }
                    FilterChip(
                        selected = allSelected,
                        onClick = {
                            selectedKeys = if (allSelected) emptySet() else allKeys
                        },
                        label = { Text(if (allSelected) "Clear All" else "Select All") }
                    )
                }
            }

            if (selectedKeys.isNotEmpty()) {
                val chosenPairs = filtered
                    .filter { "${it.personA}_${it.personB}" in selectedKeys }
                    .map { it.personA to it.personB }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    Button(
                        onClick = {
                            selectedKeys = emptySet()
                            onBulkAction(true, chosenPairs)
                        },
                        modifier = Modifier.weight(1f)
                    ) {
                        Text("Merge Selected (${chosenPairs.size})")
                    }
                    OutlinedButton(
                        onClick = {
                            selectedKeys = emptySet()
                            onBulkAction(false, chosenPairs)
                        },
                        modifier = Modifier.weight(1f)
                    ) {
                        Text("Not Same (${chosenPairs.size})")
                    }
                }
            }

            if (isLoading) {
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier.fillMaxWidth().padding(vertical = 32.dp)
                ) {
                    CircularProgressIndicator()
                }
            } else if (filtered.isEmpty()) {
                Text(
                    text = "No duplicate cluster pairs found at ${(minSimFilter * 100).toInt()}%+ similarity (checking people with 5+ photos).",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(vertical = 24.dp)
                )
            } else {
                LazyColumn(
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(max = 380.dp)
                ) {
                    lazyListItems(filtered, key = { "${it.personA}_${it.personB}" }) { pair ->
                        val key = "${pair.personA}_${pair.personB}"
                        val isChecked = key in selectedKeys
                        Surface(
                            shape = RoundedCornerShape(14.dp),
                            tonalElevation = if (isChecked) 4.dp else 1.dp,
                            color = if (isChecked) MaterialTheme.colorScheme.primaryContainer
                            else MaterialTheme.colorScheme.surfaceVariant,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    selectedKeys = if (isChecked) selectedKeys - key else selectedKeys + key
                                }
                        ) {
                            Column(
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                                modifier = Modifier.padding(10.dp)
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        Checkbox(
                                            checked = isChecked,
                                            onCheckedChange = { checked ->
                                                selectedKeys = if (checked) selectedKeys + key else selectedKeys - key
                                            }
                                        )
                                        Text(
                                            text = "${(pair.similarity * 100).toInt()}% match",
                                            style = MaterialTheme.typography.titleSmall,
                                            fontWeight = FontWeight.Bold,
                                            color = MaterialTheme.colorScheme.primary
                                        )
                                    }
                                }
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    DuplicateAvatar(uri = pair.coverUriA, crop = pair.coverCropA, context = context)
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(
                                            text = pair.nameA,
                                            style = MaterialTheme.typography.labelLarge,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                        Text("${pair.photoCountA} photos", style = MaterialTheme.typography.labelSmall)
                                    }
                                    DuplicateAvatar(uri = pair.coverUriB, crop = pair.coverCropB, context = context)
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(
                                            text = pair.nameB,
                                            style = MaterialTheme.typography.labelLarge,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                        Text("${pair.photoCountB} photos", style = MaterialTheme.typography.labelSmall)
                                    }
                                }

                                if (pair.clashCount > 0) {
                                    val worstPct = pair.worstClashSim?.let { "${(it * 100).toInt()}%" } ?: "?"
                                    val badge = if (pair.collageLikely) {
                                        "Collage/B612/Mirror likely (${pair.clashCount} shared, lowest $worstPct)"
                                    } else {
                                        "Blocked by ${pair.clashCount} same-photo clashes (lowest $worstPct)"
                                    }
                                    Text(
                                        text = badge,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = if (pair.collageLikely) MaterialTheme.colorScheme.primary
                                        else MaterialTheme.colorScheme.error,
                                        modifier = Modifier.padding(start = 12.dp)
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun DuplicateAvatar(
    uri: String?,
    crop: FloatArray?,
    context: android.content.Context
) {
    Box(
        modifier = Modifier
            .size(44.dp)
            .clip(CircleShape)
            .background(MaterialTheme.colorScheme.surface)
    ) {
        if (uri != null) {
            val cropKey = remember(crop) { crop?.contentHashCode() ?: 0 }
            val transforms = remember(uri, cropKey) {
                if (crop != null && crop.size == 4) {
                    listOf(FaceCropTransformation(crop[0], crop[1], crop[2], crop[3]))
                } else emptyList()
            }
            AsyncImage(
                model = ImageRequest.Builder(context)
                    .data(uri)
                    .size(160)
                    .transformations(transforms)
                    .build(),
                contentDescription = "Face",
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
        }
    }
}
