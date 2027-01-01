package com.djgallery.app.ui.screens

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.RotateLeft
import androidx.compose.material.icons.automirrored.filled.RotateRight
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Flip
import androidx.compose.material.icons.filled.Save
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.djgallery.app.ai.ImageDecoder
import com.djgallery.app.data.local.MediaEntity
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import kotlin.math.min

private enum class CropAspect(val label: String, val ratio: Float?) {
    FREE("Original", null),
    SQUARE("1:1", 1f),
    FOUR_THREE("4:3", 4f / 3f),
    SIXTEEN_NINE("16:9", 16f / 9f)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PhotoEditorScreen(
    media: MediaEntity,
    onSaved: (String) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var baseBitmap by remember(media.mediaStoreId) { mutableStateOf<Bitmap?>(null) }
    var loadFailed by remember(media.mediaStoreId) { mutableStateOf(false) }
    var rotationDeg by rememberSaveable(media.mediaStoreId) { mutableIntStateOf(0) }
    var flipHorizontal by rememberSaveable(media.mediaStoreId) { mutableStateOf(false) }
    var flipVertical by rememberSaveable(media.mediaStoreId) { mutableStateOf(false) }
    var cropAspectName by rememberSaveable(media.mediaStoreId) { mutableStateOf(CropAspect.FREE.name) }
    val cropAspect = CropAspect.entries.firstOrNull { it.name == cropAspectName } ?: CropAspect.FREE
    var brightness by rememberSaveable(media.mediaStoreId) { mutableFloatStateOf(0f) } // -80..80
    var contrast by rememberSaveable(media.mediaStoreId) { mutableFloatStateOf(1f) }   // 0.5..1.8
    var saturation by rememberSaveable(media.mediaStoreId) { mutableFloatStateOf(1f) } // 0..2
    var isSaving by remember { mutableStateOf(false) }
    var showDiscardDialog by remember { mutableStateOf(false) }
    var didExit by remember { mutableStateOf(false) }
    val hasEdits = rotationDeg != 0 ||
        flipHorizontal ||
        flipVertical ||
        cropAspect != CropAspect.FREE ||
        kotlin.math.abs(brightness) > 0.5f ||
        kotlin.math.abs(contrast - 1f) > 0.01f ||
        kotlin.math.abs(saturation - 1f) > 0.01f

    fun requestExit() {
        if (isSaving || didExit) return
        if (hasEdits) {
            showDiscardDialog = true
        } else {
            didExit = true
            onBack()
        }
    }

    androidx.activity.compose.BackHandler(enabled = hasEdits || isSaving) {
        requestExit()
    }

    LaunchedEffect(media.mediaStoreId) {
        loadFailed = false
        val loaded = withContext(Dispatchers.Default) {
            val rgb = ImageDecoder.decodeScaledRgb(context, media.contentUri, maxDim = 1600) ?: return@withContext null
            Bitmap.createBitmap(rgb.argbPixels, rgb.width, rgb.height, Bitmap.Config.ARGB_8888)
        }
        baseBitmap = loaded
        loadFailed = (loaded == null)
    }

    var previewBitmap by remember(media.mediaStoreId) { mutableStateOf<Bitmap?>(null) }

    LaunchedEffect(baseBitmap, rotationDeg, flipHorizontal, flipVertical, cropAspect, brightness, contrast, saturation) {
        val src = baseBitmap ?: run {
            previewBitmap = null
            return@LaunchedEffect
        }
        val rendered = withContext(Dispatchers.Default) {
            renderEditedBitmap(src, rotationDeg, flipHorizontal, flipVertical, cropAspect, brightness, contrast, saturation)
        }
        previewBitmap = rendered
    }

    // Clear references on dispose and let ART GC safely reclaim native bitmap memory
    // (avoids "Canvas: trying to use a recycled bitmap" crashes during render/save races).
    DisposableEffect(media.mediaStoreId) {
        onDispose {
            previewBitmap = null
            baseBitmap = null
        }
    }

    Scaffold(
        containerColor = Color.Black,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color.Black,
                    titleContentColor = Color.White,
                    navigationIconContentColor = Color.White,
                    actionIconContentColor = Color.White
                ),
                navigationIcon = {
                    IconButton(enabled = !isSaving, onClick = ::requestExit) {
                        Icon(Icons.Filled.Close, contentDescription = "Close editor")
                    }
                },
                title = {
                    Column {
                        Text("Edit Copy")
                        Text(
                            text = "Saves a new copy (max 1600px)",
                            style = MaterialTheme.typography.labelSmall,
                            color = Color.White.copy(alpha = 0.7f)
                        )
                    }
                },
                actions = {
                    if (hasEdits && !isSaving) {
                        androidx.compose.material3.TextButton(
                            onClick = {
                                rotationDeg = 0
                                flipHorizontal = false
                                flipVertical = false
                                cropAspectName = CropAspect.FREE.name
                                brightness = 0f
                                contrast = 1f
                                saturation = 1f
                            }
                        ) {
                            Text("Reset", color = Color.White)
                        }
                    }
                    Button(
                        enabled = !isSaving && previewBitmap != null,
                        onClick = {
                            val currentPreview = previewBitmap ?: return@Button
                            isSaving = true
                            scope.launch {
                                val ok = saveEditedCopy(context, media, currentPreview)
                                isSaving = false
                                onSaved(if (ok) "Saved copy to Pictures/DJ Gallery Edits" else "Failed to save edited copy")
                                if (ok && !didExit) {
                                    didExit = true
                                    onBack()
                                }
                            }
                        },
                        modifier = Modifier.padding(end = 8.dp)
                    ) {
                        if (isSaving) {
                            CircularProgressIndicator(
                                strokeWidth = 2.dp,
                                color = Color.White,
                                modifier = Modifier.width(16.dp).height(16.dp)
                            )
                        } else {
                            Icon(Icons.Filled.Save, contentDescription = null)
                        }
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(if (isSaving) "Saving..." else "Save")
                    }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .background(Color.Black)
                    .padding(12.dp)
            ) {
                val currentPreview = previewBitmap
                if (currentPreview != null) {
                    Image(
                        bitmap = currentPreview.asImageBitmap(),
                        contentDescription = "Edited preview",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier.fillMaxSize()
                    )
                } else if (loadFailed) {
                    Text(
                        text = "Could not open image for editing.",
                        color = Color.White.copy(alpha = 0.85f),
                        style = MaterialTheme.typography.bodyLarge
                    )
                } else {
                    CircularProgressIndicator(color = Color.White)
                }
            }

            Column(
                verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MaterialTheme.colorScheme.surface)
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 16.dp, vertical = 12.dp)
            ) {
                Row(
                    horizontalArrangement = Arrangement.SpaceEvenly,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    IconButton(enabled = !isSaving, onClick = { rotationDeg = (rotationDeg + 270) % 360 }) {
                        Icon(Icons.AutoMirrored.Filled.RotateLeft, contentDescription = "Rotate left")
                    }
                    IconButton(enabled = !isSaving, onClick = { rotationDeg = (rotationDeg + 90) % 360 }) {
                        Icon(Icons.AutoMirrored.Filled.RotateRight, contentDescription = "Rotate right")
                    }
                    IconButton(enabled = !isSaving, onClick = { flipHorizontal = !flipHorizontal }) {
                        Icon(Icons.Filled.Flip, contentDescription = "Flip horizontal")
                    }
                    FilterChip(
                        enabled = !isSaving,
                        selected = flipVertical,
                        onClick = { flipVertical = !flipVertical },
                        label = { Text("Flip V") }
                    )
                }

                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState())
                ) {
                    CropAspect.entries.forEach { aspect ->
                        FilterChip(
                            enabled = !isSaving,
                            selected = cropAspect == aspect,
                            onClick = { cropAspectName = aspect.name },
                            label = { Text(aspect.label) }
                        )
                    }
                }

                AdjustmentRow("Brightness", brightness, -80f..80f, valueText = String.format(Locale.US, "%+.0f", brightness), enabled = !isSaving) { brightness = it }
                AdjustmentRow("Contrast", contrast, 0.5f..1.8f, valueText = String.format(Locale.US, "%.2f×", contrast), enabled = !isSaving) { contrast = it }
                AdjustmentRow("Saturation", saturation, 0f..2f, valueText = String.format(Locale.US, "%.0f%%", saturation * 100f), enabled = !isSaving) { saturation = it }
                Spacer(modifier = Modifier.height(4.dp))
            }
        }
    }

    if (showDiscardDialog) {
        androidx.compose.material3.AlertDialog(
            onDismissRequest = { showDiscardDialog = false },
            title = { Text("Discard changes?") },
            text = { Text("Your unsaved edits will be lost.") },
            confirmButton = {
                androidx.compose.material3.TextButton(
                    onClick = {
                        showDiscardDialog = false
                        didExit = true
                        onBack()
                    }
                ) {
                    Text("Discard", color = MaterialTheme.colorScheme.error)
                }
            },
            dismissButton = {
                androidx.compose.material3.TextButton(onClick = { showDiscardDialog = false }) {
                    Text("Keep Editing")
                }
            }
        )
    }
}

@Composable
private fun AdjustmentRow(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    valueText: String,
    enabled: Boolean = true,
    onChange: (Float) -> Unit
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier.fillMaxWidth()
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium,
            modifier = Modifier.width(76.dp)
        )
        Slider(
            value = value,
            onValueChange = onChange,
            valueRange = range,
            enabled = enabled,
            modifier = Modifier.weight(1f)
        )
        Text(
            text = valueText,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.width(44.dp)
        )
    }
}

private fun renderEditedBitmap(
    src: Bitmap,
    rotationDeg: Int,
    flipH: Boolean,
    flipV: Boolean,
    aspect: CropAspect,
    brightness: Float,
    contrast: Float,
    saturation: Float
): Bitmap {
    val matrix = Matrix().apply {
        postScale(if (flipH) -1f else 1f, if (flipV) -1f else 1f)
        postRotate(rotationDeg.toFloat())
    }
    val transformed = Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)

    val cropped = if (aspect.ratio != null) {
        val targetRatio = aspect.ratio
        val w = transformed.width
        val h = transformed.height
        val curRatio = w.toFloat() / h.toFloat()
        val cropW = if (curRatio > targetRatio) (h * targetRatio).toInt() else w
        val cropH = if (curRatio > targetRatio) h else (w / targetRatio).toInt()
        val x0 = ((w - cropW) / 2).coerceAtLeast(0)
        val y0 = ((h - cropH) / 2).coerceAtLeast(0)
        Bitmap.createBitmap(transformed, x0, y0, min(cropW, w - x0), min(cropH, h - y0))
    } else {
        transformed
    }

    val output = Bitmap.createBitmap(cropped.width, cropped.height, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(output)
    val satMatrix = ColorMatrix().apply { setSaturation(saturation) }
    val t = (-0.5f * contrast + 0.5f) * 255f + brightness
    val contrastMatrix = ColorMatrix(
        floatArrayOf(
            contrast, 0f, 0f, 0f, t,
            0f, contrast, 0f, 0f, t,
            0f, 0f, contrast, 0f, t,
            0f, 0f, 0f, 1f, 0f
        )
    )
    satMatrix.postConcat(contrastMatrix)
    val paint = Paint().apply { colorFilter = ColorMatrixColorFilter(satMatrix) }
    canvas.drawBitmap(cropped, 0f, 0f, paint)
    if (cropped !== transformed && cropped !== src && !cropped.isRecycled) {
        cropped.recycle()
    }
    if (transformed !== src && !transformed.isRecycled) {
        transformed.recycle()
    }
    return output
}

private suspend fun saveEditedCopy(context: Context, original: MediaEntity, edited: Bitmap): Boolean =
    withContext(Dispatchers.IO) {
        try {
            val base = original.displayName.substringBeforeLast('.')
            val newName = "${base}_edit_${System.currentTimeMillis() % 100000}.jpg"
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, newName)
                put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/DJ Gallery Edits")
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }
            }
            val destUri: Uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: return@withContext false
            val wrote = context.contentResolver.openOutputStream(destUri)?.use { out ->
                edited.compress(Bitmap.CompressFormat.JPEG, 92, out)
            } ?: false
            if (!wrote) {
                context.contentResolver.delete(destUri, null, null)
                return@withContext false
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                context.contentResolver.update(
                    destUri,
                    ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) },
                    null,
                    null
                )
            }
            true
        } catch (_: Exception) {
            false
        }
    }
