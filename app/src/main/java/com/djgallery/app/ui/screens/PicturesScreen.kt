package com.djgallery.app.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.FavoriteBorder
import androidx.compose.material.icons.filled.GridView
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.SelectAll
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.ui.components.DateGroupedMediaGrid

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PicturesScreen(
    mediaList: List<MediaEntity>,
    clutterCount: Int,
    hideClutter: Boolean,
    gridColumns: Int,
    selectedIds: Set<Long>,
    isPartialAccess: Boolean,
    onGrantMoreAccess: () -> Unit,
    onToggleHideClutter: () -> Unit,
    onChangeColumns: (Int) -> Unit,
    onOpenSearch: () -> Unit,
    onOpenSettings: () -> Unit,
    onMediaClick: (MediaEntity) -> Unit,
    onToggleSelect: (MediaEntity) -> Unit,
    onToggleDaySelection: (List<Long>) -> Unit,
    onSelectAll: () -> Unit,
    onClearSelection: () -> Unit,
    onFavoriteSelected: () -> Unit,
    onCopyToAlbumSelected: () -> Unit,
    onShareSelected: () -> Unit,
    onTrashSelected: () -> Unit
) {
    val selectionMode = selectedIds.isNotEmpty()

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        contentWindowInsets = WindowInsets(0),
        topBar = {
            if (selectionMode) {
                TopAppBar(
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.surface
                    ),
                    navigationIcon = {
                        IconButton(onClick = onClearSelection) {
                            Icon(Icons.Filled.Close, contentDescription = "Clear selection")
                        }
                    },
                    title = {
                        Text(
                            text = "${selectedIds.size} selected",
                            style = MaterialTheme.typography.titleLarge
                        )
                    },
                    actions = {
                        IconButton(onClick = onSelectAll) {
                            Icon(Icons.Filled.SelectAll, contentDescription = "Select all")
                        }
                    }
                )
            } else {
                TopAppBar(
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.background
                    ),
                    title = {
                        Column {
                            Text(
                                text = "Pictures",
                                style = MaterialTheme.typography.headlineMedium,
                                fontWeight = FontWeight.Bold
                            )
                            Text(
                                text = "${mediaList.size} items",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    },
                    actions = {
                        IconButton(onClick = onOpenSearch) {
                            Icon(Icons.Filled.Search, contentDescription = "Search")
                        }
                        IconButton(
                            onClick = {
                                val next = when (gridColumns) {
                                    3 -> 4
                                    4 -> 5
                                    else -> 3
                                }
                                onChangeColumns(next)
                            }
                        ) {
                            Icon(Icons.Filled.GridView, contentDescription = "Change grid columns")
                        }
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
            Column(modifier = Modifier.fillMaxSize()) {
                if (isPartialAccess) {
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.primaryContainer
                        ),
                        shape = RoundedCornerShape(16.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 4.dp)
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 14.dp, vertical = 6.dp)
                        ) {
                            Text(
                                text = "Limited photo access enabled",
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.weight(1f)
                            )
                            TextButton(onClick = onGrantMoreAccess) {
                                Text("Manage")
                            }
                        }
                    }
                }

                if (clutterCount > 0 && !selectionMode) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 2.dp)
                    ) {
                        FilterChip(
                            selected = hideClutter,
                            onClick = onToggleHideClutter,
                            label = {
                                Text(
                                    if (hideClutter) "Showing camera/clean ($clutterCount hidden)"
                                    else "Hide clutter ($clutterCount)"
                                )
                            }
                        )
                    }
                }

                if (mediaList.isEmpty()) {
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier.fillMaxSize()
                    ) {
                        Text(
                            text = if (hideClutter) "No non-clutter photos found" else "No photos or videos found",
                            style = MaterialTheme.typography.bodyLarge,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                } else {
                    DateGroupedMediaGrid(
                        mediaList = mediaList,
                        columns = gridColumns,
                        selectedIds = selectedIds,
                        onMediaClick = { item ->
                            if (selectionMode) onToggleSelect(item) else onMediaClick(item)
                        },
                        onMediaLongClick = onToggleSelect,
                        onToggleDaySelection = onToggleDaySelection,
                        onPinchColumnsChange = onChangeColumns,
                        contentPadding = PaddingValues(bottom = if (selectionMode) 108.dp else 12.dp),
                        modifier = Modifier.fillMaxSize()
                    )
                }
            }

            if (selectionMode) {
                Surface(
                    tonalElevation = 6.dp,
                    shadowElevation = 8.dp,
                    shape = RoundedCornerShape(24.dp),
                    color = MaterialTheme.colorScheme.surface,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(horizontal = 16.dp, vertical = 12.dp)
                ) {
                    Row(
                        horizontalArrangement = Arrangement.SpaceEvenly,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 6.dp, vertical = 6.dp)
                    ) {
                        androidx.compose.material3.TextButton(
                            onClick = onFavoriteSelected,
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(Icons.Filled.FavoriteBorder, contentDescription = "Favorite")
                                Text("Favorite", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                        androidx.compose.material3.TextButton(
                            onClick = onCopyToAlbumSelected,
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(Icons.Filled.ContentCopy, contentDescription = "Copy to album")
                                Text("Copy", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                        androidx.compose.material3.TextButton(
                            onClick = onShareSelected,
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(Icons.Filled.Share, contentDescription = "Share")
                                Text("Share", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                        androidx.compose.material3.TextButton(
                            onClick = onTrashSelected,
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(
                                    Icons.Filled.DeleteOutline,
                                    contentDescription = "Move to Trash",
                                    tint = MaterialTheme.colorScheme.error
                                )
                                Text("Trash", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.error)
                            }
                        }
                    }
                }
            }
        }
    }
}
