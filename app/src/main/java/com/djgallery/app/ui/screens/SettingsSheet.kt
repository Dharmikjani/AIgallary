package com.djgallery.app.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.djgallery.app.data.prefs.GallerySettings
import com.djgallery.app.data.prefs.RecognizerProfile
import com.djgallery.app.data.prefs.ScanSpeedMode
import com.djgallery.app.data.prefs.StrictnessLevel
import com.djgallery.app.data.prefs.ThemeMode

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsBottomSheet(
    settings: GallerySettings,
    onThemeChange: (ThemeMode) -> Unit,
    onStrictnessChange: (StrictnessLevel) -> Unit,
    onScanSpeedChange: (ScanSpeedMode) -> Unit,
    onRecognizerProfileChange: (RecognizerProfile) -> Unit,
    onFlipTtaChange: (Boolean) -> Unit,
    onIncludeVideosChange: (Boolean) -> Unit,
    onAutoScanChange: (Boolean) -> Unit,
    onSkipClutterScanChange: (Boolean) -> Unit,
    onRequireChargingChange: (Boolean) -> Unit,
    onShowHiddenPeopleChange: (Boolean) -> Unit,
    onSyncMediaStore: () -> Unit,
    onReclusterAll: () -> Unit,
    onRescanAll: () -> Unit,
    onExportBackup: () -> Unit,
    onImportBackup: () -> Unit,
    onDismiss: () -> Unit
) {
    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            verticalArrangement = Arrangement.spacedBy(12.dp),
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 10.dp)
        ) {
            Text(
                text = "DJ Gallery Settings",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold
            )

            Text("Theme", style = MaterialTheme.typography.titleMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ThemeMode.entries.forEach { mode ->
                    FilterChip(
                        selected = settings.themeMode == mode,
                        onClick = { onThemeChange(mode) },
                        label = { Text(mode.label) }
                    )
                }
            }

            Text("Face Detection Model", style = MaterialTheme.typography.titleMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ScanSpeedMode.entries.forEach { mode ->
                    FilterChip(
                        selected = settings.scanSpeedMode == mode,
                        onClick = { onScanSpeedChange(mode) },
                        label = { Text(mode.label) }
                    )
                }
            }
            Text(
                text = settings.scanSpeedMode.description,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            Text("Face Recognizer Model", style = MaterialTheme.typography.titleMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                RecognizerProfile.entries.forEach { profile ->
                    FilterChip(
                        selected = settings.recognizerProfile == profile,
                        onClick = { onRecognizerProfileChange(profile) },
                        label = {
                            Text(if (profile == RecognizerProfile.EXTREME_ADAFACE) "Extreme" else "Fast")
                        }
                    )
                }
            }
            Text(
                text = "${settings.recognizerProfile.description} • Isolated v${settings.recognizerProfile.modelVersion}",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            SettingSwitchRow(
                title = "Flip TTA (Horizontal Mirror)",
                subtitle = "Averages normal + mirrored embeddings for better accuracy (~2× slower)",
                checked = settings.enableFlipTta,
                onCheckedChange = onFlipTtaChange
            )

            SettingSwitchRow(
                title = "Include videos in face scan",
                subtitle = "Samples up to 6 keyframes per video & adds seek chips in viewer",
                checked = settings.includeVideosInFaceScan,
                onCheckedChange = onIncludeVideosChange
            )

            Text("Face Grouping Strictness", style = MaterialTheme.typography.titleMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                StrictnessLevel.entries.forEach { level ->
                    FilterChip(
                        selected = settings.strictness == level,
                        onClick = { onStrictnessChange(level) },
                        label = { Text(level.label) }
                    )
                }
            }
            Text(
                text = settings.strictness.description,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            SettingSwitchRow(
                title = "Auto-scan new photos",
                subtitle = "Automatically group faces in new camera photos",
                checked = settings.autoScanNewPhotos,
                onCheckedChange = onAutoScanChange
            )

            SettingSwitchRow(
                title = "Skip clutter in face scan",
                subtitle = "Skips screenshots, WhatsApp memes, bills & documents",
                checked = settings.skipClutterInFaceScan,
                onCheckedChange = onSkipClutterScanChange
            )

            SettingSwitchRow(
                title = "Index only while charging",
                subtitle = "Saves battery on Galaxy M14 5G during large scans",
                checked = settings.requireCharging,
                onCheckedChange = onRequireChargingChange
            )

            SettingSwitchRow(
                title = "Show hidden people",
                subtitle = "Include people you chose to hide in People tab",
                checked = settings.showHiddenPeople,
                onCheckedChange = onShowHiddenPeopleChange
            )

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                OutlinedButton(
                    onClick = {
                        onSyncMediaStore()
                        onDismiss()
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Refresh")
                }
                OutlinedButton(
                    onClick = {
                        onReclusterAll()
                        onDismiss()
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Re-cluster")
                }
                OutlinedButton(
                    onClick = {
                        onRescanAll()
                        onDismiss()
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Rescan All")
                }
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                OutlinedButton(
                    onClick = {
                        onExportBackup()
                        onDismiss()
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Export Backup")
                }
                OutlinedButton(
                    onClick = {
                        onImportBackup()
                        onDismiss()
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Import Backup")
                }
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun SettingSwitchRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 10.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}
