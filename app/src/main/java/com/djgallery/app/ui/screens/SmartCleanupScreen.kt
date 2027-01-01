package com.djgallery.app.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CleaningServices
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.Star
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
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
import androidx.compose.ui.unit.dp
import coil.compose.AsyncImage
import coil.request.ImageRequest
import com.djgallery.app.ai.DuplicateGroup
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.ui.theme.OneUiGreen

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SmartCleanupScreen(
    allMedia: List<MediaEntity>,
    groups: List<DuplicateGroup>,
    isScanning: Boolean,
    progress: Float,
    onStartScan: () -> Unit,
    onCancelScan: () -> Unit,
    onTrashItems: (List<MediaEntity>) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    val mediaById = remember(allMedia) { allMedia.associateBy { it.mediaStoreId } }
    val groupIdsKey = remember(groups) {
        groups.map { g -> g.groupId to g.items.map { it.mediaStoreId } }
    }
    var selectedToTrash by remember(groupIdsKey) {
        // Pre-select all non-best duplicates so 1 tap cleans them safely via Android Trash dialog
        mutableStateOf(
            groups.flatMap { g ->
                g.items.filter { it.mediaStoreId != g.recommendedKeepId }.map { it.mediaStoreId }
            }.toSet()
        )
    }
    var pendingBestTrashId by remember { mutableStateOf<Long?>(null) }
    val effectiveTrashIds = remember(selectedToTrash, mediaById) {
        selectedToTrash.filter { it in mediaById }.toSet()
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                },
                title = {
                    Column {
                        Text("Smart Cleanup", style = MaterialTheme.typography.titleLarge)
                        Text(
                            text = "Offline bursts, duplicates & blur detection",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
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
            LazyColumn(
                contentPadding = PaddingValues(start = 14.dp, end = 14.dp, top = 8.dp, bottom = 92.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
                modifier = Modifier.fillMaxSize()
            ) {
                item {
                    Card(
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                        shape = RoundedCornerShape(20.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            verticalArrangement = Arrangement.spacedBy(10.dp),
                            modifier = Modifier.padding(16.dp)
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = if (isScanning) "Analyzing sharpness & similarity..."
                                        else if (groups.isEmpty()) "Ready to find similar shots"
                                        else "${groups.size} similar groups found",
                                        style = MaterialTheme.typography.titleMedium,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                    Text(
                                        text = "Best sharp shot is auto-marked BEST. Trash keeps files recoverable for 30 days.",
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                }
                                if (isScanning) {
                                    OutlinedButton(onClick = onCancelScan) { Text("Stop") }
                                } else {
                                    Button(onClick = onStartScan) {
                                        Icon(Icons.Filled.CleaningServices, contentDescription = null, modifier = Modifier.size(16.dp))
                                        Spacer(modifier = Modifier.width(6.dp))
                                        Text(if (groups.isEmpty()) "Scan" else "Rescan")
                                    }
                                }
                            }
                            if (groups.isNotEmpty() && !isScanning) {
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    OutlinedButton(onClick = {
                                        selectedToTrash = groups.flatMap { g ->
                                            g.items.filter { it.mediaStoreId != g.recommendedKeepId }.map { it.mediaStoreId }
                                        }.toSet()
                                    }) { Text("Select Extras") }
                                    OutlinedButton(onClick = { selectedToTrash = emptySet() }) { Text("Clear All") }
                                }
                            }
                            if (isScanning) {
                                LinearProgressIndicator(
                                    progress = { progress.coerceIn(0f, 1f) },
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(6.dp)
                                        .clip(RoundedCornerShape(3.dp))
                                )
                            }
                        }
                    }
                }

                if (!isScanning && groups.isEmpty()) {
                    item {
                        Text(
                            text = "No duplicate or burst groups detected yet.\nTap Scan to analyze your photos locally.",
                            style = MaterialTheme.typography.bodyLarge,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = TextAlign.Center,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 48.dp)
                        )
                    }
                } else {
                    items(groups, key = { it.groupId }) { group ->
                        val resolvedItems = remember(group.items, mediaById) {
                            group.items.mapNotNull { h -> mediaById[h.mediaStoreId]?.let { h to it } }
                        }
                        if (resolvedItems.size >= 2) {
                            Card(
                                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                                shape = RoundedCornerShape(18.dp),
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Column(
                                    verticalArrangement = Arrangement.spacedBy(8.dp),
                                    modifier = Modifier.padding(12.dp)
                                ) {
                                    Text(
                                        text = "Group #${group.groupId} • ${resolvedItems.size} similar photos",
                                        style = MaterialTheme.typography.titleMedium
                                    )
                                    LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    items(resolvedItems, key = { it.first.mediaStoreId }) { (hashed, media) ->
                                        val isBest = hashed.mediaStoreId == group.recommendedKeepId
                                        val markedTrash = hashed.mediaStoreId in selectedToTrash
                                        Box(
                                            modifier = Modifier
                                                .size(124.dp)
                                                .clip(RoundedCornerShape(14.dp))
                                                .background(MaterialTheme.colorScheme.surfaceVariant)
                                                .border(
                                                    width = if (isBest || markedTrash) 2.5.dp else 0.dp,
                                                    color = when {
                                                        markedTrash -> MaterialTheme.colorScheme.error
                                                        isBest -> OneUiGreen
                                                        else -> Color.Transparent
                                                    },
                                                    shape = RoundedCornerShape(14.dp)
                                                )
                                                .clickable {
                                                    if (markedTrash) {
                                                        selectedToTrash = selectedToTrash - hashed.mediaStoreId
                                                    } else if (isBest) {
                                                        pendingBestTrashId = hashed.mediaStoreId
                                                    } else {
                                                        selectedToTrash = selectedToTrash + hashed.mediaStoreId
                                                    }
                                                }
                                        ) {
                                            AsyncImage(
                                                model = ImageRequest.Builder(context)
                                                    .data(media.contentUri)
                                                    .size(280)
                                                    .build(),
                                                contentDescription = media.displayName,
                                                contentScale = ContentScale.Crop,
                                                modifier = Modifier.fillMaxSize()
                                            )
                                            if (isBest) {
                                                Surface(
                                                    color = OneUiGreen,
                                                    shape = RoundedCornerShape(8.dp),
                                                    modifier = Modifier
                                                        .align(Alignment.BottomStart)
                                                        .padding(6.dp)
                                                ) {
                                                    Row(
                                                        verticalAlignment = Alignment.CenterVertically,
                                                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                                    ) {
                                                        Icon(
                                                            Icons.Filled.Star,
                                                            contentDescription = null,
                                                            tint = Color.White,
                                                            modifier = Modifier.size(11.dp)
                                                        )
                                                        Spacer(modifier = Modifier.width(3.dp))
                                                        Text(
                                                            "BEST",
                                                            color = Color.White,
                                                            style = MaterialTheme.typography.labelMedium
                                                        )
                                                    }
                                                }
                                            }
                                            Box(
                                                contentAlignment = Alignment.Center,
                                                modifier = Modifier
                                                    .align(Alignment.TopEnd)
                                                    .padding(6.dp)
                                                    .size(22.dp)
                                                    .clip(CircleShape)
                                                    .background(
                                                        if (markedTrash) MaterialTheme.colorScheme.error
                                                        else Color.Black.copy(alpha = 0.45f)
                                                    )
                                            ) {
                                                if (markedTrash) {
                                                    Icon(
                                                        Icons.Filled.Check,
                                                        contentDescription = "Trash selected",
                                                        tint = Color.White,
                                                        modifier = Modifier.size(13.dp)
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
                }
            }

            if (effectiveTrashIds.isNotEmpty() && !isScanning) {
                Button(
                    onClick = {
                        val items = effectiveTrashIds.mapNotNull { mediaById[it] }
                        if (items.isNotEmpty()) {
                            onTrashItems(items)
                        }
                    },
                    shape = RoundedCornerShape(20.dp),
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 14.dp)
                        .height(52.dp)
                ) {
                    Icon(Icons.Filled.DeleteOutline, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    val reclaimBytes = effectiveTrashIds.sumOf { id -> mediaById[id]?.sizeBytes ?: 0L }
                    val sizeLabel = when {
                        reclaimBytes >= 1024L * 1024L * 1024L -> String.format(java.util.Locale.US, "%.2f GB", reclaimBytes / (1024f * 1024f * 1024f))
                        reclaimBytes >= 1024L * 1024L -> String.format(java.util.Locale.US, "%.1f MB", reclaimBytes / (1024f * 1024f))
                        reclaimBytes >= 1024L -> String.format(java.util.Locale.US, "%.0f KB", reclaimBytes / 1024f)
                        else -> ""
                    }
                    val photoWord = if (effectiveTrashIds.size == 1) "photo" else "photos"
                    val ctaText = if (sizeLabel.isNotEmpty()) {
                        "Move ${effectiveTrashIds.size} $photoWord to Trash ($sizeLabel)"
                    } else {
                        "Move ${effectiveTrashIds.size} $photoWord to Trash"
                    }
                    Text(ctaText)
                }
            }
        }
    }

    pendingBestTrashId?.let { bestId ->
        AlertDialog(
            onDismissRequest = { pendingBestTrashId = null },
            title = { Text("Trash the BEST shot?") },
            text = {
                Text("This photo was marked as the sharpest/best shot in its group. Are you sure you want to mark it for Trash?")
            },
            confirmButton = {
                Button(
                    onClick = {
                        selectedToTrash = selectedToTrash + bestId
                        pendingBestTrashId = null
                    }
                ) {
                    Text("Mark for Trash")
                }
            },
            dismissButton = {
                TextButton(onClick = { pendingBestTrashId = null }) {
                    Text("Keep")
                }
            }
        )
    }
}
