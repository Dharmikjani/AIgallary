package com.djgallery.app.ui.components

import android.text.format.DateUtils
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.systemGestureExclusion
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.outlined.Circle
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.AsyncImage
import coil.request.ImageRequest
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.ui.theme.OneUiHeart
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

private sealed interface TimelineGridEntry {
    data class Header(
        val key: String,
        val title: String,
        val bubbleLabel: String,
        val dayMediaIds: List<Long>
    ) : TimelineGridEntry

    data class Item(
        val media: MediaEntity,
        val bubbleLabel: String
    ) : TimelineGridEntry
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun DateGroupedMediaGrid(
    mediaList: List<MediaEntity>,
    columns: Int,
    selectedIds: Set<Long>,
    onMediaClick: (MediaEntity) -> Unit,
    onMediaLongClick: (MediaEntity) -> Unit,
    onToggleDaySelection: ((List<Long>) -> Unit)? = null,
    onPinchColumnsChange: ((Int) -> Unit)? = null,
    contentPadding: PaddingValues = PaddingValues(bottom = 16.dp),
    modifier: Modifier = Modifier
) {
    val entries = remember(mediaList) { buildTimelineEntries(mediaList) }
    val gridState = rememberLazyGridState()
    val scope = rememberCoroutineScope()
    val selectionActive = selectedIds.isNotEmpty()
    var isScrubbing by remember { mutableStateOf(false) }
    var scrubFraction by remember { mutableFloatStateOf(0f) }

    val totalItems = entries.size
    val showScrubber by remember(totalItems) {
        derivedStateOf { totalItems > 45 }
    }
    val scrollFraction by remember(totalItems) {
        derivedStateOf {
            if (totalItems <= 1) 0f
            else {
                val layoutInfo = gridState.layoutInfo
                val lastVisible = layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: gridState.firstVisibleItemIndex
                val maxFirst = (totalItems - (lastVisible - gridState.firstVisibleItemIndex + 1)).coerceAtLeast(1)
                (gridState.firstVisibleItemIndex.toFloat() / maxFirst.toFloat()).coerceIn(0f, 1f)
            }
        }
    }
    val activeBubbleText by remember(entries) {
        derivedStateOf {
            val idx = if (isScrubbing) {
                (scrubFraction * (entries.size - 1).coerceAtLeast(0)).roundToInt()
            } else {
                gridState.firstVisibleItemIndex
            }.coerceIn(0, (entries.size - 1).coerceAtLeast(0))
            when (val e = entries.getOrNull(idx)) {
                is TimelineGridEntry.Header -> e.bubbleLabel
                is TimelineGridEntry.Item -> e.bubbleLabel
                null -> ""
            }
        }
    }

    // 2-finger pinch guard: never consumes 1-finger vertical scrolling and won't restart mid-pinch
    val latestColumns by androidx.compose.runtime.rememberUpdatedState(columns)
    val latestOnPinchColumnsChange by androidx.compose.runtime.rememberUpdatedState(onPinchColumnsChange)
    val pinchModifier = if (onPinchColumnsChange != null) {
        Modifier.pointerInput(Unit) {
            awaitEachGesture {
                awaitFirstDown(requireUnconsumed = false)
                var accum = 1f
                while (true) {
                    val event = awaitPointerEvent()
                    val pressed = event.changes.count { it.pressed }
                    if (pressed == 0) break
                    if (pressed >= 2) {
                        val zoom = event.calculateZoom()
                        if (zoom != 1f) {
                            accum *= zoom
                            val curCols = latestColumns
                            if (accum > 1.28f && curCols > 3) {
                                latestOnPinchColumnsChange?.invoke(curCols - 1)
                                accum = 1f
                            } else if (accum < 0.78f && curCols < 5) {
                                latestOnPinchColumnsChange?.invoke(curCols + 1)
                                accum = 1f
                            }
                            event.changes.forEach { it.consume() }
                        }
                    }
                }
            }
        }
    } else {
        Modifier
    }

    BoxWithConstraints(modifier = modifier) {
        val trackHeightPx = constraints.maxHeight.toFloat().coerceAtLeast(1f)
        val thumbHeightPx = with(LocalDensity.current) { 44.dp.toPx() }
        val usableTrackPx = (trackHeightPx - thumbHeightPx).coerceAtLeast(1f)
        val activeFraction = if (isScrubbing) scrubFraction else scrollFraction
        val thumbOffsetY = (activeFraction * usableTrackPx).roundToInt()

        LazyVerticalGrid(
            state = gridState,
            columns = GridCells.Fixed(columns),
            modifier = Modifier
                .fillMaxSize()
                .then(pinchModifier),
            contentPadding = contentPadding,
            horizontalArrangement = Arrangement.spacedBy(2.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            items(
                items = entries,
                key = { entry ->
                    when (entry) {
                        is TimelineGridEntry.Header -> "h_${entry.key}"
                        is TimelineGridEntry.Item -> "m_${entry.media.mediaStoreId}"
                    }
                },
                span = { entry ->
                    when (entry) {
                        is TimelineGridEntry.Header -> GridItemSpan(columns)
                        is TimelineGridEntry.Item -> GridItemSpan(1)
                    }
                }
            ) { entry ->
                when (entry) {
                    is TimelineGridEntry.Header -> {
                        val allDaySelected = entry.dayMediaIds.isNotEmpty() &&
                            entry.dayMediaIds.all { it in selectedIds }
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable(enabled = selectionActive && onToggleDaySelection != null) {
                                    onToggleDaySelection?.invoke(entry.dayMediaIds)
                                }
                                .padding(horizontal = 12.dp, vertical = 9.dp)
                        ) {
                            Text(
                                text = entry.title,
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onBackground
                            )
                            if (selectionActive && onToggleDaySelection != null) {
                                Icon(
                                    imageVector = if (allDaySelected) Icons.Filled.Check else Icons.Outlined.Circle,
                                    contentDescription = "Select day",
                                    tint = if (allDaySelected) MaterialTheme.colorScheme.primary
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.size(20.dp)
                                )
                            }
                        }
                    }

                    is TimelineGridEntry.Item -> {
                        MediaGridTile(
                            media = entry.media,
                            isSelected = entry.media.mediaStoreId in selectedIds,
                            selectionActive = selectionActive,
                            onClick = { onMediaClick(entry.media) },
                            onLongClick = { onMediaLongClick(entry.media) }
                        )
                    }
                }
            }
        }

        // Samsung-style draggable fast-scroll thumb + floating date bubble
        if (showScrubber) {
            val density = LocalDensity.current
            val minBubbleY = with(density) { 8.dp.roundToPx() }
            val bubbleReservePx = with(density) { 48.dp.toPx() }
            if (isScrubbing && activeBubbleText.isNotEmpty()) {
                Surface(
                    color = MaterialTheme.colorScheme.surface.copy(alpha = 0.94f),
                    shadowElevation = 6.dp,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .offset {
                            IntOffset(
                                x = 0,
                                y = thumbOffsetY.coerceIn(
                                    minBubbleY,
                                    (trackHeightPx - bubbleReservePx).roundToInt().coerceAtLeast(minBubbleY)
                                )
                            )
                        }
                        .padding(end = 44.dp)
                ) {
                    Text(
                        text = activeBubbleText,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                    )
                }
            }

            Box(
                modifier = Modifier
                    .align(Alignment.CenterEnd)
                    .fillMaxHeight()
                    .padding(bottom = contentPadding.calculateBottomPadding())
                    .width(44.dp)
                    .systemGestureExclusion()
                    .pointerInput(entries.size, usableTrackPx, thumbHeightPx) {
                        detectVerticalDragGestures(
                            onDragStart = { offset ->
                                isScrubbing = true
                                val frac = ((offset.y - thumbHeightPx * 0.5f) / usableTrackPx).coerceIn(0f, 1f)
                                scrubFraction = frac
                                val idx = (frac * (entries.size - 1)).roundToInt().coerceIn(0, entries.lastIndex)
                                scope.launch { gridState.scrollToItem(idx) }
                            },
                            onVerticalDrag = { change, _ ->
                                change.consume()
                                val frac = ((change.position.y - thumbHeightPx * 0.5f) / usableTrackPx).coerceIn(0f, 1f)
                                scrubFraction = frac
                                val idx = (frac * (entries.size - 1)).roundToInt().coerceIn(0, entries.lastIndex)
                                scope.launch { gridState.scrollToItem(idx) }
                            },
                            onDragEnd = { isScrubbing = false },
                            onDragCancel = { isScrubbing = false }
                        )
                    }
            ) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .offset { IntOffset(0, thumbOffsetY) }
                        .padding(end = 4.dp)
                        .size(width = if (isScrubbing) 8.dp else 5.dp, height = 44.dp)
                        .clip(RoundedCornerShape(4.dp))
                        .background(
                            if (isScrubbing) MaterialTheme.colorScheme.primary
                            else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.55f)
                        )
                )
            }
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun MediaGridTile(
    media: MediaEntity,
    isSelected: Boolean,
    selectionActive: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val request = remember(media.contentUri) {
        ImageRequest.Builder(context)
            .data(media.contentUri)
            .size(280)
            .crossfade(false)
            .build()
    }

    Box(
        modifier = modifier
            .aspectRatio(1f)
            .background(MaterialTheme.colorScheme.surfaceVariant)
            .combinedClickable(
                onClick = onClick,
                onLongClick = onLongClick
            )
    ) {
        AsyncImage(
            model = request,
            contentDescription = media.displayName,
            contentScale = ContentScale.Crop,
            modifier = Modifier
                .fillMaxSize()
                .then(if (isSelected) Modifier.padding(4.dp).clip(RoundedCornerShape(8.dp)) else Modifier)
        )

        if (media.isVideo) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(4.dp)
                    .background(Color.Black.copy(alpha = 0.62f), RoundedCornerShape(6.dp))
                    .padding(horizontal = 5.dp, vertical = 2.dp)
            ) {
                Icon(
                    imageVector = Icons.Filled.PlayArrow,
                    contentDescription = null,
                    tint = Color.White,
                    modifier = Modifier.size(12.dp)
                )
                if (media.durationMs > 0L) {
                    Spacer(modifier = Modifier.width(2.dp))
                    Text(
                        text = formatDuration(media.durationMs),
                        color = Color.White,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }
        }

        if (media.isFavorite && !isSelected) {
            Icon(
                imageVector = Icons.Filled.Favorite,
                contentDescription = "Favorite",
                tint = OneUiHeart,
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(5.dp)
                    .size(15.dp)
            )
        }

        if (selectionActive) {
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(6.dp)
                    .size(22.dp)
                    .clip(CircleShape)
                    .background(
                        if (isSelected) MaterialTheme.colorScheme.primary
                        else Color.Black.copy(alpha = 0.45f)
                    )
                    .border(1.5.dp, Color.White, CircleShape)
            ) {
                if (isSelected) {
                    Icon(
                        imageVector = Icons.Filled.Check,
                        contentDescription = "Selected",
                        tint = Color.White,
                        modifier = Modifier.size(14.dp)
                    )
                }
            }
        }
    }
}

private fun buildTimelineEntries(items: List<MediaEntity>): List<TimelineGridEntry> {
    if (items.isEmpty()) return emptyList()
    val dayFmt = SimpleDateFormat("yyyy-MM-dd", Locale.getDefault())
    val displayFmt = SimpleDateFormat("EEE, dd MMM yyyy", Locale.getDefault())
    val bubbleFmt = SimpleDateFormat("MMM yyyy", Locale.getDefault())
    val cal = Calendar.getInstance()
    val todayKey = dayFmt.format(cal.time)
    cal.add(Calendar.DAY_OF_YEAR, -1)
    val yesterdayKey = dayFmt.format(cal.time)

    val grouped = LinkedHashMap<String, MutableList<MediaEntity>>()
    for (item in items) {
        val key = dayFmt.format(Date(item.dateTakenMs))
        grouped.getOrPut(key) { mutableListOf() }.add(item)
    }

    val out = ArrayList<TimelineGridEntry>(items.size + grouped.size)
    for ((key, dayItems) in grouped) {
        val sampleDate = Date(dayItems.first().dateTakenMs)
        val title = when {
            key == todayKey || DateUtils.isToday(dayItems.first().dateTakenMs) -> "Today"
            key == yesterdayKey -> "Yesterday"
            else -> displayFmt.format(sampleDate)
        }
        val bubble = bubbleFmt.format(sampleDate)
        out.add(TimelineGridEntry.Header(key, title, bubble, dayItems.map { it.mediaStoreId }))
        for (item in dayItems) {
            out.add(TimelineGridEntry.Item(item, bubble))
        }
    }
    return out
}

fun formatDuration(ms: Long): String {
    val totalSec = (ms / 1000L).coerceAtLeast(0L)
    val hours = totalSec / 3600L
    val mins = (totalSec % 3600L) / 60L
    val secs = totalSec % 60L
    return if (hours > 0) {
        String.format(Locale.US, "%d:%02d:%02d", hours, mins, secs)
    } else {
        String.format(Locale.US, "%d:%02d", mins, secs)
    }
}
