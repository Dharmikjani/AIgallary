package com.djgallery.app.ui.screens

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.CallSplit
import androidx.compose.material.icons.automirrored.filled.MergeType
import androidx.compose.material.icons.filled.AccountCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.PersonOff
import androidx.compose.material.icons.filled.PushPin
import androidx.compose.material.icons.filled.SelectAll
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.outlined.PushPin
import androidx.compose.material.icons.outlined.Visibility
import androidx.compose.material.icons.outlined.VisibilityOff
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.ui.GalleryViewModel
import com.djgallery.app.ui.components.DateGroupedMediaGrid

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PersonDetailScreen(
    personId: Long,
    viewModel: GalleryViewModel,
    onBack: () -> Unit,
    onMediaClick: (List<MediaEntity>, MediaEntity) -> Unit,
    onShareSelected: (List<MediaEntity>) -> Unit
) {
    val person by viewModel.observePerson(personId).collectAsStateWithLifecycle(initialValue = null)
    val mediaList by viewModel.observePersonMedia(personId).collectAsStateWithLifecycle(initialValue = emptyList())
    val allPersons by viewModel.allPersonsForPicker.collectAsStateWithLifecycle()
    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val selectedIds by viewModel.selectedMediaIds.collectAsStateWithLifecycle()

    var showRenameDialog by remember { mutableStateOf(false) }
    var showMergeDialog by remember { mutableStateOf(false) }
    var showSplitDialog by remember { mutableStateOf(false) }

    val validIds = remember(mediaList) { mediaList.mapTo(HashSet()) { it.mediaStoreId } }
    val effectiveSelectedIds = remember(selectedIds, validIds) {
        selectedIds.filterTo(HashSet()) { it in validIds }
    }
    val selectionMode = effectiveSelectedIds.isNotEmpty()

    BackHandler(enabled = selectionMode) {
        viewModel.clearMediaSelection()
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background
                ),
                navigationIcon = {
                    IconButton(
                        onClick = {
                            if (selectionMode) viewModel.clearMediaSelection() else onBack()
                        }
                    ) {
                        Icon(
                            imageVector = if (selectionMode) Icons.Filled.Close else Icons.AutoMirrored.Filled.ArrowBack,
                            contentDescription = "Back"
                        )
                    }
                },
                title = {
                    Column {
                        Text(
                            text = if (selectionMode) {
                                "${effectiveSelectedIds.size} selected"
                            } else {
                                person?.name ?: "Unnamed Person"
                            },
                            style = MaterialTheme.typography.titleLarge,
                            maxLines = 1,
                            overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis
                        )
                        if (!selectionMode) {
                            Text(
                                text = "${mediaList.size} photos",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                },
                actions = {
                    if (selectionMode) {
                        IconButton(onClick = { viewModel.selectAll(mediaList.map { it.mediaStoreId }) }) {
                            Icon(Icons.Filled.SelectAll, contentDescription = "Select all")
                        }
                    } else if (person != null) {
                        IconButton(onClick = { showRenameDialog = true }) {
                            Icon(Icons.Filled.Edit, contentDescription = "Rename")
                        }
                        IconButton(onClick = { showMergeDialog = true }) {
                            Icon(Icons.AutoMirrored.Filled.MergeType, contentDescription = "Merge into another person")
                        }
                        IconButton(
                            onClick = {
                                viewModel.setPersonPinned(personId, !(person?.isPinned ?: false))
                            }
                        ) {
                            Icon(
                                imageVector = if (person?.isPinned == true) Icons.Filled.PushPin else Icons.Outlined.PushPin,
                                contentDescription = if (person?.isPinned == true) "Unpin person" else "Pin person"
                            )
                        }
                        IconButton(
                            onClick = {
                                viewModel.setPersonHidden(personId, !(person?.isHidden ?: false))
                            }
                        ) {
                            Icon(
                                imageVector = if (person?.isHidden == true) Icons.Outlined.Visibility else Icons.Outlined.VisibilityOff,
                                contentDescription = if (person?.isHidden == true) "Unhide person" else "Hide person"
                            )
                        }
                    }
                }
            )
        }
    ) { padding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            if (mediaList.isEmpty()) {
                Box(contentAlignment = Alignment.Center, modifier = Modifier.fillMaxSize()) {
                    Text(
                        text = "No photos in this person cluster",
                        style = MaterialTheme.typography.bodyLarge,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            } else {
                DateGroupedMediaGrid(
                    mediaList = mediaList,
                    columns = settings.gridColumns,
                    selectedIds = effectiveSelectedIds,
                    onMediaClick = { item ->
                        if (selectionMode) {
                            viewModel.toggleMediaSelection(item.mediaStoreId)
                        } else {
                            onMediaClick(mediaList, item)
                        }
                    },
                    onMediaLongClick = { item ->
                        viewModel.toggleMediaSelection(item.mediaStoreId)
                    },
                    onToggleDaySelection = viewModel::toggleDaySelection,
                    contentPadding = PaddingValues(bottom = if (selectionMode) 108.dp else 16.dp),
                    modifier = Modifier.fillMaxSize()
                )
            }

            if (selectionMode) {
                Surface(
                    tonalElevation = 6.dp,
                    shadowElevation = 8.dp,
                    shape = RoundedCornerShape(24.dp),
                    color = MaterialTheme.colorScheme.surface,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(horizontal = 16.dp, vertical = 14.dp)
                ) {
                    Row(
                        horizontalArrangement = Arrangement.SpaceEvenly,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 6.dp, vertical = 6.dp)
                    ) {
                        if (effectiveSelectedIds.size == 1) {
                            androidx.compose.material3.TextButton(
                                onClick = {
                                    viewModel.setPersonCoverFromMedia(personId, effectiveSelectedIds.first())
                                    viewModel.clearMediaSelection()
                                },
                                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp)
                            ) {
                                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                    Icon(Icons.Filled.AccountCircle, contentDescription = "Set as cover face")
                                    Text("Cover", style = MaterialTheme.typography.labelSmall)
                                }
                            }
                        }
                        androidx.compose.material3.TextButton(
                            onClick = {
                                viewModel.rejectMediaFacesFromPerson(effectiveSelectedIds, personId)
                            },
                            contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp)
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(
                                    Icons.Filled.PersonOff,
                                    contentDescription = "Not this person",
                                    tint = MaterialTheme.colorScheme.error
                                )
                                Text("Wrong", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.error)
                            }
                        }
                        androidx.compose.material3.TextButton(
                            onClick = { showSplitDialog = true },
                            contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp)
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(Icons.AutoMirrored.Filled.CallSplit, contentDescription = "Split into new person")
                                Text("Split", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                        androidx.compose.material3.TextButton(
                            onClick = {
                                viewModel.ignoreMediaFacesFromPerson(effectiveSelectedIds, personId)
                            },
                            contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp)
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(Icons.Outlined.VisibilityOff, contentDescription = "Ignore face boxes")
                                Text("Ignore", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                        androidx.compose.material3.TextButton(
                            onClick = {
                                val chosen = mediaList.filter { it.mediaStoreId in effectiveSelectedIds }
                                onShareSelected(chosen)
                            },
                            contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp)
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(Icons.Filled.Share, contentDescription = "Share")
                                Text("Share", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }
                }
            }
        }
    }

    if (showRenameDialog) {
        RenamePersonDialog(
            initialName = person?.name.orEmpty(),
            onDismiss = { showRenameDialog = false },
            onConfirm = { newName ->
                viewModel.renamePerson(personId, newName)
                showRenameDialog = false
            }
        )
    }

    if (showMergeDialog) {
        AssignPersonDialog(
            title = "Merge \"${person?.name ?: "Unnamed"}\" into...",
            persons = allPersons.filter { it.personId != personId },
            onDismiss = { showMergeDialog = false },
            onSelectPerson = { targetId ->
                viewModel.mergePersons(listOf(personId), targetId)
                showMergeDialog = false
                onBack()
            },
            onCreateNewPerson = { newName ->
                viewModel.renamePerson(personId, newName)
                showMergeDialog = false
            },
            createFieldLabel = "Search person or rename current",
            createButtonPrefix = "Rename to"
        )
    }

    if (showSplitDialog) {
        RenamePersonDialog(
            title = "Split to New Person",
            initialName = "",
            onDismiss = { showSplitDialog = false },
            onConfirm = { newName ->
                viewModel.splitMediaFacesToNewPerson(
                    mediaIds = effectiveSelectedIds,
                    oldPersonId = personId,
                    newName = newName.takeIf { it.isNotBlank() }
                )
                showSplitDialog = false
            }
        )
    }
}
