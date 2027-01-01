package com.djgallery.app.ui.screens

import android.text.format.Formatter
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.CallSplit
import androidx.compose.material.icons.automirrored.filled.VolumeOff
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.AccountCircle
import androidx.compose.material.icons.filled.AddBox
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.DriveFileRenameOutline
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.filled.FavoriteBorder
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.PersonOff
import androidx.compose.material.icons.filled.ScreenRotation
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.SwapHoriz
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.VisibilityOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.media3.common.MediaItem
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import coil.compose.AsyncImage
import coil.compose.AsyncImagePainter
import coil.request.ImageRequest
import com.djgallery.app.data.local.FaceEntity
import com.djgallery.app.data.local.FaceWithPersonRow
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.local.PersonSummaryRow
import com.djgallery.app.data.media.ExifReader
import com.djgallery.app.data.media.MediaExifDetails
import com.djgallery.app.ui.GalleryViewModel
import com.djgallery.app.ui.components.FaceCropTransformation
import com.djgallery.app.ui.theme.OneUiBlue
import com.djgallery.app.ui.theme.OneUiGreen
import com.djgallery.app.ui.theme.OneUiHeart
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

@OptIn(ExperimentalFoundationApi::class, ExperimentalMaterial3Api::class)
@Composable
fun ViewerScreen(
    mediaList: List<MediaEntity>,
    initialMediaId: Long,
    viewModel: GalleryViewModel,
    onBack: () -> Unit,
    onOpenPerson: (Long) -> Unit,
    onEditClick: (MediaEntity) -> Unit,
    onFavoriteClick: (MediaEntity) -> Unit,
    onShareClick: (MediaEntity) -> Unit,
    onCopyToAlbumClick: (MediaEntity) -> Unit,
    onTrashClick: (MediaEntity) -> Unit
) {
    if (mediaList.isEmpty()) {
        LaunchedEffect(Unit) { onBack() }
        return
    }

    val initialIndex = remember(initialMediaId, mediaList) {
        mediaList.indexOfFirst { it.mediaStoreId == initialMediaId }.coerceAtLeast(0)
    }
    val pagerState = rememberPagerState(initialPage = initialIndex, pageCount = { mediaList.size })
    val currentMedia = mediaList.getOrElse(pagerState.currentPage) { mediaList.first() }

    val faces by viewModel.observeFacesForMedia(currentMedia.mediaStoreId)
        .collectAsStateWithLifecycle(initialValue = emptyList())
    val allPersons by viewModel.allPersonsForPicker.collectAsStateWithLifecycle()

    var showChrome by remember { mutableStateOf(true) }
    var showFacesOverlay by remember { mutableStateOf(false) }
    var manualDrawMode by remember { mutableStateOf(false) }
    var viewRotationDeg by remember { mutableFloatStateOf(0f) }
    var isCurrentZoomed by remember { mutableStateOf(false) }
    var showInfoSheet by remember { mutableStateOf(false) }
    var showRenameFileDialog by remember { mutableStateOf(false) }
    var selectedFaceForSheet by remember { mutableStateOf<FaceWithPersonRow?>(null) }
    var pendingManualBox by remember { mutableStateOf<FloatArray?>(null) }
    var showPersonPickerForFace by remember { mutableStateOf<FaceWithPersonRow?>(null) }
    var showSplitFaceDialogForFace by remember { mutableStateOf<FaceWithPersonRow?>(null) }
    var showRenamePersonDialog by remember { mutableStateOf<Pair<Long, String?>?>(null) }

    var lastPageWasVideo by remember { mutableStateOf(mediaList.getOrNull(pagerState.currentPage)?.isVideo == true) }

    val dateFormatter = remember { SimpleDateFormat("dd MMM yyyy, hh:mm a", Locale.getDefault()) }

    androidx.activity.compose.BackHandler(enabled = manualDrawMode) {
        manualDrawMode = false
    }

    LaunchedEffect(pagerState.currentPage) {
        manualDrawMode = false
        isCurrentZoomed = false
        viewRotationDeg = 0f
        val curIsVideo = mediaList.getOrNull(pagerState.currentPage)?.isVideo == true
        if (lastPageWasVideo && !curIsVideo) {
            showChrome = true
        }
        lastPageWasVideo = curIsVideo
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        HorizontalPager(
            state = pagerState,
            beyondBoundsPageCount = 1,
            userScrollEnabled = !isCurrentZoomed && !manualDrawMode,
            modifier = Modifier.fillMaxSize()
        ) { page ->
            val item = mediaList[page]
            if (item.isVideo) {
                VideoViewerPage(
                    media = item,
                    faces = if (page == pagerState.currentPage) faces else emptyList(),
                    isActivePage = page == pagerState.currentPage,
                    showChrome = showChrome,
                    onChromeToggle = { visible -> showChrome = visible }
                )
            } else {
                PhotoViewerPage(
                    media = item,
                    faces = if (page == pagerState.currentPage) faces else emptyList(),
                    showFacesOverlay = showFacesOverlay && page == pagerState.currentPage,
                    manualDrawMode = manualDrawMode && page == pagerState.currentPage,
                    viewRotationDeg = if (page == pagerState.currentPage) viewRotationDeg else 0f,
                    onTapPhoto = { showChrome = !showChrome },
                    onSwipeDownClose = onBack,
                    onSwipeUpDetails = { showInfoSheet = true },
                    onZoomChanged = { zoomed ->
                        if (page == pagerState.currentPage) isCurrentZoomed = zoomed
                    },
                    onFaceClicked = { face -> selectedFaceForSheet = face },
                    onManualBoxDrawn = { l, t, r, b ->
                        manualDrawMode = false
                        pendingManualBox = floatArrayOf(l, t, r, b)
                    }
                )
            }
        }

        // Top bar with proper statusBarsPadding()
        AnimatedVisibility(
            visible = showChrome,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier.align(Alignment.TopCenter)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color.Black.copy(alpha = 0.56f))
                    .statusBarsPadding()
                    .padding(vertical = 8.dp, horizontal = 6.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.weight(1f)) {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back", tint = Color.White)
                    }
                    Column {
                        Text(
                            text = dateFormatter.format(Date(currentMedia.dateTakenMs)),
                            color = Color.White,
                            style = MaterialTheme.typography.titleMedium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "${currentMedia.bucketName} • ${pagerState.currentPage + 1}/${mediaList.size}",
                            color = Color.White.copy(alpha = 0.72f),
                            style = MaterialTheme.typography.labelMedium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }

                if (!currentMedia.isVideo) {
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(end = 6.dp)) {
                        IconButton(
                            onClick = {
                                manualDrawMode = false
                                viewRotationDeg = when (viewRotationDeg) {
                                    0f -> -90f
                                    -90f -> 90f
                                    else -> 0f
                                }
                            }
                        ) {
                            Icon(
                                Icons.Filled.ScreenRotation,
                                contentDescription = "Rotate view",
                                tint = if (viewRotationDeg != 0f) OneUiBlue else Color.White
                            )
                        }
                        FilterChip(
                            selected = showFacesOverlay,
                            onClick = {
                                showFacesOverlay = !showFacesOverlay
                                if (!showFacesOverlay) manualDrawMode = false
                            },
                            colors = androidx.compose.material3.FilterChipDefaults.filterChipColors(
                                containerColor = Color.Black.copy(alpha = 0.65f),
                                labelColor = Color.White,
                                iconColor = Color.White,
                                selectedContainerColor = OneUiBlue,
                                selectedLabelColor = Color.White,
                                selectedLeadingIconColor = Color.White
                            ),
                            label = {
                                Text(
                                    text = if (faces.isEmpty()) "Faces" else "Faces (${faces.size})",
                                    fontSize = 12.sp
                                )
                            },
                            leadingIcon = {
                                Icon(Icons.Filled.Face, contentDescription = null, modifier = Modifier.size(16.dp))
                            }
                        )
                        if (showFacesOverlay) {
                            FilterChip(
                                selected = manualDrawMode,
                                onClick = { manualDrawMode = !manualDrawMode },
                                colors = androidx.compose.material3.FilterChipDefaults.filterChipColors(
                                    containerColor = Color.Black.copy(alpha = 0.65f),
                                    labelColor = Color.White,
                                    iconColor = Color.White,
                                    selectedContainerColor = OneUiBlue,
                                    selectedLabelColor = Color.White,
                                    selectedLeadingIconColor = Color.White
                                ),
                                label = { Text("Tag", fontSize = 12.sp) },
                                leadingIcon = {
                                    Icon(Icons.Filled.AddBox, contentDescription = null, modifier = Modifier.size(16.dp))
                                }
                            )
                        }
                    }
                }
            }
        }

        if (manualDrawMode) {
            Surface(
                color = OneUiBlue,
                shape = RoundedCornerShape(20.dp),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .statusBarsPadding()
                    .padding(top = 68.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp)
                ) {
                    Text(
                        text = "Drag a box over the missed face",
                        color = Color.White,
                        style = MaterialTheme.typography.labelMedium
                    )
                    IconButton(
                        onClick = { manualDrawMode = false },
                        modifier = Modifier.size(40.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Close,
                            contentDescription = "Cancel",
                            tint = Color.White,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
            }
        }

        // Bottom Samsung-style action bar with proper navigationBarsPadding()
        AnimatedVisibility(
            visible = showChrome,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier.align(Alignment.BottomCenter)
        ) {
            Row(
                horizontalArrangement = Arrangement.SpaceEvenly,
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color.Black.copy(alpha = 0.6f))
                    .navigationBarsPadding()
                    .padding(vertical = 8.dp)
            ) {
                IconButton(onClick = { onFavoriteClick(currentMedia) }) {
                    Icon(
                        imageVector = if (currentMedia.isFavorite) Icons.Filled.Favorite else Icons.Filled.FavoriteBorder,
                        contentDescription = "Favorite",
                        tint = if (currentMedia.isFavorite) OneUiHeart else Color.White
                    )
                }
                if (!currentMedia.isVideo) {
                    IconButton(onClick = { onEditClick(currentMedia) }) {
                        Icon(Icons.Filled.Edit, contentDescription = "Edit copy", tint = Color.White)
                    }
                }
                IconButton(onClick = { onShareClick(currentMedia) }) {
                    Icon(Icons.Filled.Share, contentDescription = "Share", tint = Color.White)
                }
                IconButton(onClick = { showInfoSheet = true }) {
                    Icon(Icons.Filled.Info, contentDescription = "Details", tint = Color.White)
                }
                IconButton(onClick = { onTrashClick(currentMedia) }) {
                    Icon(Icons.Filled.DeleteOutline, contentDescription = "Trash", tint = Color.White)
                }
            }
        }
    }

    // EXIF Info + File Actions Sheet
    if (showInfoSheet) {
        val context = LocalContext.current
        var exif by remember(currentMedia.mediaStoreId) { mutableStateOf(MediaExifDetails()) }
        LaunchedEffect(currentMedia.mediaStoreId) {
            exif = ExifReader.readDetails(context, currentMedia.contentUri, currentMedia.isVideo)
        }
        ModalBottomSheet(onDismissRequest = { showInfoSheet = false }) {
            Column(
                verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp)
                    .padding(bottom = 24.dp)
            ) {
                Text(
                    text = "Details",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold
                )
                DetailLine("File", currentMedia.displayName)
                DetailLine("Folder", currentMedia.relativePath.ifBlank { currentMedia.bucketName })
                DetailLine(
                    "Resolution",
                    if (currentMedia.width > 0) "${currentMedia.width} × ${currentMedia.height}" else "Unknown"
                )
                DetailLine("Size", Formatter.formatFileSize(context, currentMedia.sizeBytes))
                exif.cameraModel?.let { DetailLine("Camera", it) }
                val exposureParts = listOfNotNull(exif.fNumber, exif.exposureTime, exif.iso, exif.focalLength)
                if (exposureParts.isNotEmpty()) DetailLine("Settings", exposureParts.joinToString(" • "))
                exif.gpsLocation?.let { DetailLine("GPS", it) }
                DetailLine(
                    "Face Scan",
                    when (currentMedia.faceScanStatus) {
                        MediaEntity.STATUS_SCANNED -> "Indexed (${faces.size} faces)"
                        MediaEntity.STATUS_SKIPPED -> "Skipped"
                        MediaEntity.STATUS_ERROR -> "Unreadable"
                        else -> "Pending offline scan"
                    }
                )
                Spacer(modifier = Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                    OutlinedButton(
                        onClick = {
                            showInfoSheet = false
                            showRenameFileDialog = true
                        },
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Filled.DriveFileRenameOutline, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Rename")
                    }
                    OutlinedButton(
                        onClick = {
                            showInfoSheet = false
                            onCopyToAlbumClick(currentMedia)
                        },
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Filled.ContentCopy, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Copy to Album")
                    }
                }
            }
        }
    }

    if (showRenameFileDialog) {
        RenameFileDialog(
            initialBaseName = currentMedia.displayName.substringBeforeLast('.'),
            onDismiss = { showRenameFileDialog = false },
            onConfirm = { newBase ->
                viewModel.renameMediaFile(currentMedia, newBase)
                showRenameFileDialog = false
            }
        )
    }

    // Face Action Bottom Sheet
    selectedFaceForSheet?.let { face ->
        ModalBottomSheet(onDismissRequest = { selectedFaceForSheet = null }) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(bottom = 24.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier.padding(horizontal = 20.dp, vertical = 8.dp)
                ) {
                    val sheetCtx = LocalContext.current
                    val sheetCrop = remember(face.faceId, face.leftNorm, face.topNorm, face.rightNorm, face.bottomNorm) {
                        listOf(FaceCropTransformation(face.leftNorm, face.topNorm, face.rightNorm, face.bottomNorm))
                    }
                    AsyncImage(
                        model = ImageRequest.Builder(sheetCtx)
                            .data(currentMedia.contentUri)
                            .size(180)
                            .transformations(sheetCrop)
                            .build(),
                        contentDescription = face.personName ?: "Face",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier
                            .size(56.dp)
                            .clip(CircleShape)
                            .background(MaterialTheme.colorScheme.surfaceVariant)
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = face.personName ?: "Unnamed Person",
                            style = MaterialTheme.typography.titleLarge,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = if (face.isManualBox) "Manually tagged face"
                            else if (face.assignmentSource == FaceEntity.SOURCE_USER_CONFIRMED) "User confirmed • Quality ${(face.qualityScore * 100).toInt()}%"
                            else "Confidence ${(face.detScore * 100).toInt()}% • Quality ${(face.qualityScore * 100).toInt()}%",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
                HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))

                face.personId?.let { pid ->
                    ListItem(
                        leadingContent = { Icon(Icons.Filled.Face, contentDescription = null) },
                        headlineContent = { Text("Open person's photos") },
                        modifier = Modifier.clickable {
                            selectedFaceForSheet = null
                            onOpenPerson(pid)
                        }
                    )
                    ListItem(
                        leadingContent = { Icon(Icons.Filled.AccountCircle, contentDescription = null) },
                        headlineContent = { Text("Use as person cover photo") },
                        modifier = Modifier.clickable {
                            viewModel.setPersonCoverFace(pid, face.faceId)
                            selectedFaceForSheet = null
                        }
                    )
                    ListItem(
                        leadingContent = { Icon(Icons.Outlined.Edit, contentDescription = null) },
                        headlineContent = { Text("Rename person") },
                        modifier = Modifier.clickable {
                            selectedFaceForSheet = null
                            showRenamePersonDialog = pid to face.personName
                        }
                    )
                }

                ListItem(
                    leadingContent = { Icon(Icons.Filled.SwapHoriz, contentDescription = null) },
                    headlineContent = { Text("Move to another person") },
                    modifier = Modifier.clickable {
                        selectedFaceForSheet = null
                        showPersonPickerForFace = face
                    }
                )

                ListItem(
                    leadingContent = { Icon(Icons.AutoMirrored.Filled.CallSplit, contentDescription = null) },
                    headlineContent = { Text("Split to new person") },
                    modifier = Modifier.clickable {
                        selectedFaceForSheet = null
                        showSplitFaceDialogForFace = face
                    }
                )

                face.personId?.let { pid ->
                    ListItem(
                        leadingContent = {
                            Icon(Icons.Filled.PersonOff, contentDescription = null, tint = MaterialTheme.colorScheme.error)
                        },
                        headlineContent = { Text("Not this person") },
                        supportingContent = { Text("Permanently block & re-check other matches") },
                        modifier = Modifier.clickable {
                            viewModel.rejectFaceFromPerson(face.faceId, pid)
                            selectedFaceForSheet = null
                        }
                    )
                }

                ListItem(
                    leadingContent = { Icon(Icons.Outlined.VisibilityOff, contentDescription = null) },
                    headlineContent = { Text("Ignore / hide this face box") },
                    modifier = Modifier.clickable {
                        viewModel.ignoreFace(face.faceId)
                        selectedFaceForSheet = null
                    }
                )
            }
        }
    }

    val pickerModeManualBox = pendingManualBox
    val pickerModeFace = showPersonPickerForFace
    if (pickerModeManualBox != null || pickerModeFace != null) {
        AssignPersonDialog(
            title = if (pickerModeManualBox != null) "Tag this face as..." else "Move face to...",
            persons = allPersons,
            onDismiss = {
                pendingManualBox = null
                showPersonPickerForFace = null
            },
            onSelectPerson = { personId ->
                if (pickerModeManualBox != null) {
                    viewModel.addManualFaceTag(
                        media = currentMedia,
                        leftNorm = pickerModeManualBox[0],
                        topNorm = pickerModeManualBox[1],
                        rightNorm = pickerModeManualBox[2],
                        bottomNorm = pickerModeManualBox[3],
                        targetPersonId = personId,
                        newPersonName = null
                    )
                } else if (pickerModeFace != null) {
                    viewModel.reassignFaceToPerson(pickerModeFace.faceId, pickerModeFace.personId, personId)
                }
                pendingManualBox = null
                showPersonPickerForFace = null
            },
            onCreateNewPerson = { newName ->
                if (pickerModeManualBox != null) {
                    viewModel.addManualFaceTag(
                        media = currentMedia,
                        leftNorm = pickerModeManualBox[0],
                        topNorm = pickerModeManualBox[1],
                        rightNorm = pickerModeManualBox[2],
                        bottomNorm = pickerModeManualBox[3],
                        targetPersonId = null,
                        newPersonName = newName
                    )
                } else if (pickerModeFace != null) {
                    viewModel.splitSingleFaceToNewPerson(
                        faceId = pickerModeFace.faceId,
                        oldPersonId = pickerModeFace.personId,
                        newName = newName
                    )
                }
                pendingManualBox = null
                showPersonPickerForFace = null
            }
        )
    }

    showRenamePersonDialog?.let { (pid, currentName) ->
        RenamePersonDialog(
            initialName = currentName.orEmpty(),
            onDismiss = { showRenamePersonDialog = null },
            onConfirm = { newName ->
                viewModel.renamePerson(pid, newName)
                showRenamePersonDialog = null
            }
        )
    }

    showSplitFaceDialogForFace?.let { face ->
        RenamePersonDialog(
            title = "Split to New Person",
            initialName = "",
            onDismiss = { showSplitFaceDialogForFace = null },
            onConfirm = { newName ->
                viewModel.splitSingleFaceToNewPerson(
                    faceId = face.faceId,
                    oldPersonId = face.personId,
                    newName = newName
                )
                showSplitFaceDialogForFace = null
            }
        )
    }
}

@Composable
private fun PhotoViewerPage(
    media: MediaEntity,
    faces: List<FaceWithPersonRow>,
    showFacesOverlay: Boolean,
    manualDrawMode: Boolean,
    viewRotationDeg: Float,
    onTapPhoto: () -> Unit,
    onSwipeDownClose: () -> Unit,
    onSwipeUpDetails: () -> Unit,
    onZoomChanged: (Boolean) -> Unit,
    onFaceClicked: (FaceWithPersonRow) -> Unit,
    onManualBoxDrawn: (Float, Float, Float, Float) -> Unit
) {
    val context = LocalContext.current
    var scale by remember(media.mediaStoreId) { mutableFloatStateOf(1f) }
    var offset by remember(media.mediaStoreId) { mutableStateOf(Offset.Zero) }
    var dismissDragY by remember(media.mediaStoreId) { mutableFloatStateOf(0f) }
    var intrinsicSize by remember(media.mediaStoreId) { mutableStateOf(Size.Unspecified) }

    var dragStart by remember { mutableStateOf<Offset?>(null) }
    var dragEnd by remember { mutableStateOf<Offset?>(null) }

    LaunchedEffect(scale) {
        onZoomChanged(scale > 1.02f)
    }
    LaunchedEffect(viewRotationDeg) {
        scale = 1f
        offset = Offset.Zero
    }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .pointerInput(media.mediaStoreId, manualDrawMode) {
                if (!manualDrawMode) {
                    detectTapGestures(
                        onTap = { onTapPhoto() },
                        onDoubleTap = {
                            if (scale > 1.05f) {
                                scale = 1f
                                offset = Offset.Zero
                            } else {
                                scale = 2.5f
                            }
                        }
                    )
                }
            }
            // Custom gesture handler: leaves 1-finger horizontal drags UNCONSUMED at scale==1f
            // so HorizontalPager swipes smoothly between photos!
            .pointerInput(media.mediaStoreId, manualDrawMode) {
                if (!manualDrawMode) {
                    val slopPx = 12.dp.toPx()
                    val dismissDownPx = 80.dp.toPx()
                    val detailsUpPx = 64.dp.toPx()
                    val maxUpDragPx = 100.dp.toPx()
                    val maxDownDragPx = 160.dp.toPx()
                    awaitEachGesture {
                        awaitFirstDown(requireUnconsumed = false)
                        var verticalAccum = 0f
                        var horizontalAccum = 0f
                        var isVerticalDismiss = false

                        while (true) {
                            val event = awaitPointerEvent()
                            val pressedCount = event.changes.count { it.pressed }
                            if (pressedCount == 0) {
                                if (isVerticalDismiss) {
                                    when {
                                        dismissDragY > dismissDownPx -> onSwipeDownClose()
                                        dismissDragY < -detailsUpPx -> onSwipeUpDetails()
                                    }
                                    dismissDragY = 0f
                                }
                                break
                            }

                            if (pressedCount >= 2) {
                                val zoomChange = event.calculateZoom()
                                val panChange = event.calculatePan()
                                val newScale = (scale * zoomChange).coerceIn(1f, 5f)
                                scale = newScale
                                if (newScale > 1.01f) {
                                    val maxX = (size.width * (newScale - 1f)) * 0.5f
                                    val maxY = (size.height * (newScale - 1f)) * 0.5f
                                    offset = Offset(
                                        x = (offset.x + panChange.x).coerceIn(-maxX, maxX),
                                        y = (offset.y + panChange.y).coerceIn(-maxY, maxY)
                                    )
                                } else {
                                    offset = Offset.Zero
                                }
                                dismissDragY = 0f
                                isVerticalDismiss = false
                                event.changes.forEach { it.consume() }
                            } else if (scale > 1.01f) {
                                val panChange = event.calculatePan()
                                val maxX = (size.width * (scale - 1f)) * 0.5f
                                val maxY = (size.height * (scale - 1f)) * 0.5f
                                offset = Offset(
                                    x = (offset.x + panChange.x).coerceIn(-maxX, maxX),
                                    y = (offset.y + panChange.y).coerceIn(-maxY, maxY)
                                )
                                event.changes.forEach { it.consume() }
                            } else {
                                val panChange = event.calculatePan()
                                verticalAccum += panChange.y
                                horizontalAccum += panChange.x
                                if (!isVerticalDismiss &&
                                    abs(verticalAccum) > slopPx &&
                                    abs(verticalAccum) > abs(horizontalAccum) * 1.4f
                                ) {
                                    isVerticalDismiss = true
                                }
                                if (isVerticalDismiss) {
                                    dismissDragY = (dismissDragY + panChange.y).coerceIn(-maxUpDragPx, maxDownDragPx)
                                    event.changes.forEach { it.consume() }
                                }
                                // Otherwise: DO NOT consume! HorizontalPager receives swipe cleanly.
                            }
                        }
                    }
                }
            }
    ) {
        val boxW = constraints.maxWidth.toFloat()
        val boxH = constraints.maxHeight.toFloat()

        val imgW = when {
            intrinsicSize != Size.Unspecified && intrinsicSize.width > 0f -> intrinsicSize.width
            media.width > 0 -> media.width.toFloat()
            else -> boxW
        }
        val imgH = when {
            intrinsicSize != Size.Unspecified && intrinsicSize.height > 0f -> intrinsicSize.height
            media.height > 0 -> media.height.toFloat()
            else -> boxH
        }
        val imgAspect = imgW / max(1f, imgH)
        val boxAspect = boxW / max(1f, boxH)
        val fittedW: Float
        val fittedH: Float
        val imgLeft: Float
        val imgTop: Float
        if (imgAspect > boxAspect) {
            fittedW = boxW
            fittedH = boxW / imgAspect
            imgLeft = 0f
            imgTop = (boxH - fittedH) * 0.5f
        } else {
            fittedH = boxH
            fittedW = boxH * imgAspect
            imgLeft = (boxW - fittedW) * 0.5f
            imgTop = 0f
        }

        val rotFitScale = if (abs(viewRotationDeg) == 90f) {
            min(boxW / max(1f, fittedH), boxH / max(1f, fittedW))
        } else {
            1f
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer(
                    scaleX = scale * rotFitScale,
                    scaleY = scale * rotFitScale,
                    rotationZ = viewRotationDeg,
                    translationX = offset.x,
                    translationY = offset.y + dismissDragY
                )
        ) {
            AsyncImage(
                model = ImageRequest.Builder(context)
                    .data(media.contentUri)
                    .size(2048)
                    .build(),
                contentDescription = media.displayName,
                contentScale = ContentScale.Fit,
                onState = { state ->
                    if (state is AsyncImagePainter.State.Success) {
                        intrinsicSize = state.painter.intrinsicSize
                    }
                },
                modifier = Modifier.fillMaxSize()
            )

            if (showFacesOverlay) {
                val density = LocalDensity.current
                for (face in faces) {
                    val leftPx = imgLeft + face.leftNorm * fittedW
                    val topPx = imgTop + face.topNorm * fittedH
                    val widthPx = max(24f, (face.rightNorm - face.leftNorm) * fittedW)
                    val heightPx = max(24f, (face.bottomNorm - face.topNorm) * fittedH)
                    val boxColor = when {
                        face.isManualBox || face.assignmentSource == FaceEntity.SOURCE_USER_CONFIRMED -> OneUiGreen
                        else -> OneUiBlue
                    }

                    Box(
                        modifier = Modifier
                            .offset { IntOffset(leftPx.roundToInt(), topPx.roundToInt()) }
                            .size(with(density) { widthPx.toDp() }, with(density) { heightPx.toDp() })
                            .border(width = 2.dp, color = boxColor, shape = RoundedCornerShape(10.dp))
                            .clickable { onFaceClicked(face) }
                    )

                    Surface(
                        color = Color.Black.copy(alpha = 0.76f),
                        shape = RoundedCornerShape(10.dp),
                        modifier = Modifier
                            .offset {
                                IntOffset(leftPx.roundToInt(), (topPx + heightPx + 4f).roundToInt())
                            }
                            .clickable { onFaceClicked(face) }
                    ) {
                        val badge = when {
                            face.isManualBox -> " • Tag"
                            face.assignmentSource == FaceEntity.SOURCE_USER_CONFIRMED -> " ✓"
                            else -> ""
                        }
                        Text(
                            text = "${face.personName ?: "Name?"}$badge",
                            color = Color.White,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                }
            }

            if (manualDrawMode) {
                Canvas(
                    modifier = Modifier
                        .fillMaxSize()
                        .pointerInput(imgLeft, imgTop, fittedW, fittedH) {
                            detectDragGestures(
                                onDragStart = { pos ->
                                    dragStart = pos
                                    dragEnd = pos
                                },
                                onDrag = { change, _ ->
                                    change.consume()
                                    dragEnd = change.position
                                },
                                onDragEnd = {
                                    val s = dragStart
                                    val e = dragEnd
                                    dragStart = null
                                    dragEnd = null
                                    if (s != null && e != null && abs(e.x - s.x) > 24f && abs(e.y - s.y) > 24f) {
                                        val lNorm = ((min(s.x, e.x) - imgLeft) / fittedW).coerceIn(0f, 1f)
                                        val tNorm = ((min(s.y, e.y) - imgTop) / fittedH).coerceIn(0f, 1f)
                                        val rNorm = ((max(s.x, e.x) - imgLeft) / fittedW).coerceIn(0f, 1f)
                                        val bNorm = ((max(s.y, e.y) - imgTop) / fittedH).coerceIn(0f, 1f)
                                        if (rNorm - lNorm > 0.03f && bNorm - tNorm > 0.03f) {
                                            onManualBoxDrawn(lNorm, tNorm, rNorm, bNorm)
                                        }
                                    }
                                },
                                onDragCancel = {
                                    dragStart = null
                                    dragEnd = null
                                }
                            )
                        }
                ) {
                    val s = dragStart
                    val e = dragEnd
                    if (s != null && e != null) {
                        val topLeft = Offset(min(s.x, e.x), min(s.y, e.y))
                        val rectSize = Size(abs(e.x - s.x), abs(e.y - s.y))
                        drawRect(color = OneUiGreen, topLeft = topLeft, size = rectSize, style = Stroke(width = 6f))
                    }
                }
            }
        }
    }
}

@Composable
private fun VideoViewerPage(
    media: MediaEntity,
    faces: List<FaceWithPersonRow>,
    isActivePage: Boolean,
    showChrome: Boolean,
    onChromeToggle: (Boolean) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = androidx.compose.ui.platform.LocalLifecycleOwner.current
    var muted by remember(media.mediaStoreId) { mutableStateOf(false) }
    val player = remember(media.mediaStoreId) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(media.contentUri))
        }
    }

    LaunchedEffect(isActivePage) {
        if (isActivePage) {
            if (player.playbackState == androidx.media3.common.Player.STATE_IDLE) {
                player.prepare()
            }
            player.playWhenReady = true
        } else {
            player.playWhenReady = false
            player.pause()
        }
    }
    LaunchedEffect(muted) {
        player.volume = if (muted) 0f else 1f
    }

    DisposableEffect(lifecycleOwner, player, isActivePage) {
        val observer = androidx.lifecycle.LifecycleEventObserver { _, event ->
            when (event) {
                androidx.lifecycle.Lifecycle.Event.ON_PAUSE,
                androidx.lifecycle.Lifecycle.Event.ON_STOP -> player.pause()
                androidx.lifecycle.Lifecycle.Event.ON_RESUME -> {
                    if (isActivePage) player.playWhenReady = true
                }
                else -> {}
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    DisposableEffect(media.mediaStoreId) {
        onDispose { player.release() }
    }

    val seekableFaces = remember(faces) {
        faces.filter { it.videoTimestampMs != null }
            .sortedBy { it.videoTimestampMs ?: 0L }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        AndroidView(
            factory = { ctx ->
                PlayerView(ctx).apply {
                    this.player = player
                    useController = true
                    setControllerVisibilityListener(
                        PlayerView.ControllerVisibilityListener { visibility ->
                            onChromeToggle(visibility == android.view.View.VISIBLE)
                        }
                    )
                }
            },
            modifier = Modifier.fillMaxSize()
        )
        AnimatedVisibility(
            visible = showChrome,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.TopEnd)
                .statusBarsPadding()
                .padding(top = 64.dp, end = 16.dp)
        ) {
            Surface(
                color = Color.Black.copy(alpha = 0.56f),
                shape = CircleShape
            ) {
                IconButton(onClick = { muted = !muted }) {
                    Icon(
                        imageVector = if (muted) Icons.AutoMirrored.Filled.VolumeOff else Icons.AutoMirrored.Filled.VolumeUp,
                        contentDescription = if (muted) "Unmute" else "Mute",
                        tint = Color.White
                    )
                }
            }
        }

        AnimatedVisibility(
            visible = showChrome && seekableFaces.isNotEmpty(),
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.BottomStart)
                .navigationBarsPadding()
                .padding(bottom = 112.dp, start = 12.dp, end = 12.dp)
        ) {
            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                items(seekableFaces, key = { it.faceId }) { face ->
                    val tsMs = face.videoTimestampMs ?: 0L
                    val labelName = face.personName ?: "Unnamed"
                    FilterChip(
                        selected = false,
                        onClick = {
                            player.seekTo(tsMs)
                            player.playWhenReady = true
                        },
                        colors = androidx.compose.material3.FilterChipDefaults.filterChipColors(
                            containerColor = Color.Black.copy(alpha = 0.68f),
                            labelColor = Color.White,
                            iconColor = Color.White
                        ),
                        label = {
                            Text(
                                text = "$labelName • ${formatVideoTimestamp(tsMs)}",
                                fontSize = 12.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        },
                        leadingIcon = {
                            Icon(
                                imageVector = Icons.Filled.Face,
                                contentDescription = null,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                    )
                }
            }
        }
    }
}

private fun formatVideoTimestamp(ms: Long): String {
    val totalSec = (ms / 1000L).coerceAtLeast(0L)
    val mins = totalSec / 60L
    val secs = totalSec % 60L
    return String.format(Locale.US, "%d:%02d", mins, secs)
}

@Composable
private fun DetailLine(label: String, value: String) {
    Row(horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(0.35f)
        )
        Text(
            text = value,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.weight(0.65f)
        )
    }
}

@Composable
fun RenamePersonDialog(
    initialName: String,
    title: String = "Name Person",
    onDismiss: () -> Unit,
    onConfirm: (String) -> Unit
) {
    var text by remember { mutableStateOf(initialName) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = {
            OutlinedTextField(
                value = text,
                onValueChange = { text = it },
                singleLine = true,
                label = { Text("Person name") },
                modifier = Modifier.fillMaxWidth()
            )
        },
        confirmButton = {
            Button(onClick = { onConfirm(text) }) { Text("Save") }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        }
    )
}

@Composable
fun RenameFileDialog(
    initialBaseName: String,
    onDismiss: () -> Unit,
    onConfirm: (String) -> Unit
) {
    var text by remember { mutableStateOf(initialBaseName) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Rename File") },
        text = {
            OutlinedTextField(
                value = text,
                onValueChange = { text = it },
                singleLine = true,
                label = { Text("New file name (without extension)") },
                modifier = Modifier.fillMaxWidth()
            )
        },
        confirmButton = {
            Button(onClick = { onConfirm(text) }, enabled = text.isNotBlank()) { Text("Rename") }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        }
    )
}

@Composable
fun CopyToAlbumDialog(
    albumNames: List<String>,
    itemCount: Int = 1,
    onDismiss: () -> Unit,
    onSelectAlbum: (String) -> Unit
) {
    var customName by remember { mutableStateOf("") }
    val titleText = if (itemCount <= 1) "Copy to Album" else "Copy $itemCount items to Album"
    val filteredAlbums = remember(albumNames, customName) {
        val q = customName.trim()
        val distinct = albumNames.distinct()
        if (q.isEmpty()) distinct else distinct.filter { it.contains(q, ignoreCase = true) }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(titleText) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value = customName,
                    onValueChange = { customName = it },
                    singleLine = true,
                    label = { Text("Search or new album name") },
                    modifier = Modifier.fillMaxWidth()
                )
                if (customName.trim().isNotEmpty()) {
                    Button(
                        onClick = { onSelectAlbum(customName.trim()) },
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text("Copy to \"${customName.trim()}\"")
                    }
                }
                LazyColumn(modifier = Modifier.heightIn(max = 260.dp)) {
                    items(filteredAlbums) { name ->
                        Text(
                            text = name,
                            style = MaterialTheme.typography.bodyLarge,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(10.dp))
                                .clickable { onSelectAlbum(name) }
                                .padding(horizontal = 8.dp, vertical = 10.dp)
                        )
                    }
                }
            }
        },
        confirmButton = {},
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Close") }
        }
    )
}

@Composable
fun AssignPersonDialog(
    title: String,
    persons: List<PersonSummaryRow>,
    onDismiss: () -> Unit,
    onSelectPerson: (Long) -> Unit,
    onCreateNewPerson: (String) -> Unit,
    createFieldLabel: String = "Or create new person name",
    createButtonPrefix: String = "Create"
) {
    var newName by remember { mutableStateOf("") }
    val filteredPersons = remember(persons, newName) {
        val q = newName.trim()
        if (q.isEmpty()) persons else persons.filter { (it.name ?: "Unnamed").contains(q, ignoreCase = true) }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedTextField(
                    value = newName,
                    onValueChange = { newName = it },
                    singleLine = true,
                    label = { Text(createFieldLabel) },
                    modifier = Modifier.fillMaxWidth()
                )
                if (newName.trim().isNotEmpty()) {
                    Button(
                        onClick = { onCreateNewPerson(newName.trim()) },
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text("$createButtonPrefix \"${newName.trim()}\"")
                    }
                }
                LazyColumn(modifier = Modifier.height(220.dp)) {
                    items(filteredPersons, key = { it.personId }) { p ->
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(12.dp))
                                .clickable { onSelectPerson(p.personId) }
                                .padding(horizontal = 8.dp, vertical = 10.dp)
                        ) {
                            Box(
                                contentAlignment = Alignment.Center,
                                modifier = Modifier
                                    .size(32.dp)
                                    .clip(CircleShape)
                                    .background(MaterialTheme.colorScheme.primaryContainer)
                            ) {
                                Text(
                                    text = (p.name?.firstOrNull()?.uppercaseChar() ?: '?').toString(),
                                    fontWeight = FontWeight.Bold,
                                    color = MaterialTheme.colorScheme.onPrimaryContainer
                                )
                            }
                            Spacer(modifier = Modifier.width(12.dp))
                            Text(
                                text = p.name ?: "Person #${p.personId}",
                                style = MaterialTheme.typography.bodyLarge,
                                modifier = Modifier.weight(1f)
                            )
                            Text(
                                text = "${p.photoCount}",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                }
            }
        },
        confirmButton = {},
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Close") }
        }
    )
}
