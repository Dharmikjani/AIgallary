package com.djgallery.app.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Search
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.local.PersonSummaryRow
import com.djgallery.app.data.media.MediaRepository
import com.djgallery.app.ui.components.DateGroupedMediaGrid
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private enum class SearchTypeFilter(val label: String) {
    ALL("All"),
    PHOTOS("Photos"),
    VIDEOS("Videos"),
    FAVORITES("Favorites"),
    CLUTTER("Screenshots / Memes")
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SearchScreen(
    allMedia: List<MediaEntity>,
    namedPeople: List<PersonSummaryRow>,
    gridColumns: Int,
    onBack: () -> Unit,
    onOpenPerson: (Long) -> Unit,
    onMediaClick: (List<MediaEntity>, MediaEntity) -> Unit
) {
    var query by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf("") }
    var debouncedQuery by remember { mutableStateOf(query) }
    var typeFilterName by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf(SearchTypeFilter.ALL.name) }
    val typeFilter = SearchTypeFilter.entries.firstOrNull { it.name == typeFilterName } ?: SearchTypeFilter.ALL
    var filteredMedia by remember { mutableStateOf(allMedia) }
    var isFiltering by remember { mutableStateOf(false) }
    val keyboardController = LocalSoftwareKeyboardController.current

    LaunchedEffect(query) {
        if (query.isEmpty()) debouncedQuery = ""
        else {
            delay(180L)
            debouncedQuery = query
        }
    }

    val matchingPeople = remember(debouncedQuery, namedPeople) {
        val q = debouncedQuery.trim()
        if (q.isEmpty()) namedPeople.take(8)
        else namedPeople.filter { (it.name ?: "").contains(q, ignoreCase = true) }
    }

    LaunchedEffect(allMedia, debouncedQuery, typeFilter) {
        val q = debouncedQuery.trim().lowercase()
        isFiltering = true
        try {
            filteredMedia = withContext(Dispatchers.Default) {
                val localFormatter = SimpleDateFormat("dd MMMM yyyy EEE", Locale.getDefault())
                allMedia.filter { item ->
                    val typeOk = when (typeFilter) {
                        SearchTypeFilter.ALL -> true
                        SearchTypeFilter.PHOTOS -> !item.isVideo
                        SearchTypeFilter.VIDEOS -> item.isVideo
                        SearchTypeFilter.FAVORITES -> item.isFavorite
                        SearchTypeFilter.CLUTTER -> MediaRepository.isClutterItem(item)
                    }
                    if (!typeOk) return@filter false
                    if (q.isEmpty()) return@filter true
                    val dateText = localFormatter.format(Date(item.dateTakenMs)).lowercase()
                    item.displayName.lowercase().contains(q) ||
                        item.bucketName.lowercase().contains(q) ||
                        item.relativePath.lowercase().contains(q) ||
                        dateText.contains(q)
                }
            }
        } finally {
            isFiltering = false
        }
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
                title = { Text("Search", style = MaterialTheme.typography.titleLarge) }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .imePadding()
        ) {
            OutlinedTextField(
                value = query,
                onValueChange = { query = it },
                singleLine = true,
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                keyboardActions = KeyboardActions(onSearch = { keyboardController?.hide() }),
                leadingIcon = { Icon(Icons.Filled.Search, contentDescription = null) },
                trailingIcon = {
                    if (query.isNotEmpty()) {
                        IconButton(onClick = { query = "" }) {
                            Icon(Icons.Filled.Close, contentDescription = "Clear")
                        }
                    }
                },
                placeholder = { Text("Search folder, date, month, filename, person...") },
                shape = RoundedCornerShape(18.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 6.dp)
            )

            LazyRow(
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(SearchTypeFilter.entries) { filter ->
                    FilterChip(
                        selected = typeFilter == filter,
                        onClick = { typeFilterName = filter.name },
                        label = { Text(filter.label) }
                    )
                }
            }

            if (query != debouncedQuery || isFiltering) {
                androidx.compose.material3.LinearProgressIndicator(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 2.dp)
                )
            }

            if (matchingPeople.isNotEmpty()) {
                Text(
                    text = "People",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(start = 14.dp, top = 4.dp)
                )
                LazyRow(
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 4.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    items(matchingPeople, key = { it.personId }) { p ->
                        SuggestionChip(
                            onClick = { onOpenPerson(p.personId) },
                            label = { Text("${p.name ?: "Unnamed"} (${p.photoCount})") }
                        )
                    }
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 4.dp)
            ) {
                Text(
                    text = if (query != debouncedQuery || isFiltering) "Searching..." else "${filteredMedia.size} results",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (filteredMedia.isEmpty()) {
                Box(contentAlignment = Alignment.Center, modifier = Modifier.fillMaxSize()) {
                    Text(
                        text = if (matchingPeople.isNotEmpty() && query.isNotBlank()) {
                            "No matching filenames — tap a person above to view their photos"
                        } else if (typeFilter != SearchTypeFilter.ALL) {
                            "No matches in ${typeFilter.label} — try switching filter to All"
                        } else {
                            "No matching photos or videos"
                        },
                        style = MaterialTheme.typography.bodyLarge,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 24.dp)
                    )
                }
            } else {
                DateGroupedMediaGrid(
                    mediaList = filteredMedia,
                    columns = gridColumns,
                    selectedIds = emptySet(),
                    onMediaClick = { item -> onMediaClick(filteredMedia, item) },
                    onMediaLongClick = {},
                    contentPadding = PaddingValues(bottom = 16.dp),
                    modifier = Modifier.fillMaxSize()
                )
            }
        }
    }
}
