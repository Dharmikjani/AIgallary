package com.djgallery.app.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.BatteryChargingFull
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Group
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Palette
import androidx.compose.material.icons.filled.RadioButtonUnchecked
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Storage
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.djgallery.app.data.prefs.GallerySettings
import com.djgallery.app.data.prefs.RecognizerProfile
import com.djgallery.app.data.prefs.ScanSpeedMode
import com.djgallery.app.data.prefs.StrictnessLevel
import com.djgallery.app.data.prefs.ThemeMode

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun SettingsBottomSheet(
    settings: GallerySettings,
    onThemeChange: (ThemeMode) -> Unit,
    onStrictnessChange: (StrictnessLevel) -> Unit,
    onScanSpeedChange: (ScanSpeedMode) -> Unit,
    onRecognizerProfileChange: (RecognizerProfile) -> Unit,
    onFlipTtaChange: (Boolean) -> Unit,
    onSmartZoomChange: (Boolean) -> Unit,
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
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var showRescanConfirm by remember { mutableStateOf(false) }
    var pendingMatcherSwitch by remember { mutableStateOf<RecognizerProfile?>(null) }
    val isFastMatcher = settings.recognizerProfile == RecognizerProfile.FAST_MBF
    val isFastFinder = settings.scanSpeedMode == ScanSpeedMode.BALANCED

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState
    ) {
        Column(
            verticalArrangement = Arrangement.spacedBy(14.dp),
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 6.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Text(
                        text = "Settings",
                        style = MaterialTheme.typography.headlineSmall,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        text = "Everything runs 100% offline on your phone.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                androidx.compose.material3.IconButton(onClick = onDismiss) {
                    Icon(
                        imageVector = androidx.compose.material.icons.Icons.Filled.Close,
                        contentDescription = "Close settings"
                    )
                }
            }

            // Live summary of current scan configuration
            val profileTitle = when {
                isFastFinder && isFastMatcher && !settings.enableFlipTta -> "Fast Mode Active"
                isFastMatcher -> "Balanced Mode Active"
                else -> "Max Accuracy Mode Active"
            }
            val profileHint = when {
                isFastFinder && isFastMatcher && !settings.enableFlipTta ->
                    "Best speed for scanning large phone galleries"
                isFastMatcher ->
                    "Good mix of speed and face matching accuracy"
                else ->
                    "Slowest on phone, strongest for dark or side faces"
            }
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = profileTitle,
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier
                                .weight(1f, fill = false)
                                .padding(end = 8.dp)
                        )
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                        ) {
                            Text(
                                text = "Index v${settings.recognizerProfile.modelVersion}",
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                            )
                        }
                    }
                    Text(
                        text = profileHint,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.85f)
                    )
                    Text(
                        text = buildString {
                            append(if (isFastFinder) "2.5G Finder" else "10G Finder")
                            append(" • ")
                            append(if (isFastMatcher) "Fast MBF" else "AdaFace")
                            append(" • ")
                            append(if (settings.enableFlipTta) "Mirror ON" else "Mirror OFF")
                            if (settings.enableSmartZoom) append(" • Smart Zoom")
                            append(" • ")
                            append(if (settings.skipClutterInFaceScan) "Clutter skipped" else "All images")
                            if (settings.includeVideosInFaceScan) append(" • Videos ON")
                        },
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.8f)
                    )
                }
            }

            // Section 1: Scan Speed & Accuracy
            SettingsSectionCard(
                icon = Icons.Filled.Speed,
                title = "Scan Speed & Accuracy",
                subtitle = "Choose faster scanning or deeper face recognition"
            ) {
                Text(
                    text = "1. Face Finder",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = "Controls how thoroughly each photo is searched for faces.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Spacer(modifier = Modifier.height(2.dp))
                OptionChoiceCard(
                    title = "Fast Finder (2.5G)",
                    badge = "Recommended",
                    subtitle = "Quickly detects faces in normal photos & selfies.",
                    selected = settings.scanSpeedMode == ScanSpeedMode.BALANCED,
                    onClick = { onScanSpeedChange(ScanSpeedMode.BALANCED) }
                )
                OptionChoiceCard(
                    title = "Max Finder (10G)",
                    badge = "Slower",
                    subtitle = "Better at catching tiny, distant, or side-profile faces.",
                    selected = settings.scanSpeedMode == ScanSpeedMode.EXTREME,
                    onClick = { onScanSpeedChange(ScanSpeedMode.EXTREME) }
                )

                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))

                Text(
                    text = "2. Face Matcher",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = "Controls how accurately faces are matched to the same person.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Spacer(modifier = Modifier.height(2.dp))
                OptionChoiceCard(
                    title = "Fast Matcher (w600k_mbf)",
                    badge = "Recommended",
                    subtitle = "Much faster on phones with strong everyday accuracy.",
                    selected = settings.recognizerProfile == RecognizerProfile.FAST_MBF,
                    onClick = {
                        if (settings.recognizerProfile != RecognizerProfile.FAST_MBF) {
                            pendingMatcherSwitch = RecognizerProfile.FAST_MBF
                        }
                    }
                )
                OptionChoiceCard(
                    title = "Max Accuracy (AdaFace)",
                    badge = "Very Slow",
                    subtitle = "Strongest for low light, blur & tough angles. Uses more battery & time.",
                    selected = settings.recognizerProfile == RecognizerProfile.EXTREME_ADAFACE,
                    onClick = {
                        if (settings.recognizerProfile != RecognizerProfile.EXTREME_ADAFACE) {
                            pendingMatcherSwitch = RecognizerProfile.EXTREME_ADAFACE
                        }
                    }
                )

                InfoNoteBanner(
                    text = "Each matcher keeps its own separate index (v2 AdaFace vs v3 Fast). Switching does not erase or mix the other model's results — it simply scans for the selected one."
                )

                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))

                SettingSwitchRow(
                    title = "Double-check mirrored face",
                    subtitle = if (isFastMatcher) {
                        "Improves tricky side/dim faces. Smart-skips clear front faces on Fast Matcher."
                    } else {
                        "Always checks both normal + flipped face on AdaFace (~2× slower per face)."
                    },
                    checked = settings.enableFlipTta,
                    onCheckedChange = onFlipTtaChange
                )

                SettingSwitchRow(
                    title = "Small faces boost (Smart Zoom)",
                    subtitle = "Off by default for ~2× faster group photos. Turn ON to re-scan zoomed tiles on 3+ face crowds for tiny back-row faces.",
                    checked = settings.enableSmartZoom,
                    onCheckedChange = onSmartZoomChange
                )

                SettingSwitchRow(
                    title = "Skip screenshots & clutter",
                    subtitle = "Recommended ON — skips screenshots, memes, bills & documents to scan much faster.",
                    checked = settings.skipClutterInFaceScan,
                    onCheckedChange = onSkipClutterScanChange
                )

                SettingSwitchRow(
                    title = "Include videos in scan",
                    subtitle = "Checks up to 6 frames per video for viewer seek chips. Much slower than photos.",
                    checked = settings.includeVideosInFaceScan,
                    onCheckedChange = onIncludeVideosChange
                )
            }

            // Section 2: Face Grouping
            SettingsSectionCard(
                icon = Icons.Filled.Group,
                title = "People Grouping",
                subtitle = "Control how strictly faces are grouped together"
            ) {
                Text(
                    text = "Grouping strictness",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    StrictnessLevel.entries.forEach { level ->
                        FilterChip(
                            selected = settings.strictness == level,
                            onClick = { onStrictnessChange(level) },
                            label = { Text(level.label) }
                        )
                    }
                }
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = settings.strictness.description,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.weight(1f).padding(end = 8.dp)
                    )
                    TextButton(
                        onClick = {
                            onReclusterAll()
                            onDismiss()
                        }
                    ) {
                        Text("Re-group")
                    }
                }

                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))

                SettingSwitchRow(
                    title = "Show hidden people",
                    subtitle = "Show people you previously hid inside the People tab.",
                    checked = settings.showHiddenPeople,
                    onCheckedChange = onShowHiddenPeopleChange
                )
            }

            // Section 3: Battery & Background
            SettingsSectionCard(
                icon = Icons.Filled.BatteryChargingFull,
                title = "Battery & Heat Protection",
                subtitle = "Manage background scanning and phone temperature"
            ) {
                SettingSwitchRow(
                    title = "Auto-scan new photos",
                    subtitle = "Automatically detects faces when you take or save new photos.",
                    checked = settings.autoScanNewPhotos,
                    onCheckedChange = onAutoScanChange
                )
                SettingSwitchRow(
                    title = "Scan only while charging",
                    subtitle = "Holds background indexing until your charger is connected.",
                    checked = settings.requireCharging,
                    onCheckedChange = onRequireChargingChange
                )
                InfoNoteBanner(
                    text = "Battery heat guard: scans at full speed up to 45°C, and automatically stops if battery temperature goes above 45°C."
                )
                if (!settings.lastScanError.isNullOrBlank()) {
                    InfoNoteBanner(text = "Last scan alert: ${settings.lastScanError}")
                }
            }

            // Section 4: Appearance
            SettingsSectionCard(
                icon = Icons.Filled.Palette,
                title = "Appearance",
                subtitle = "Choose the app look"
            ) {
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    ThemeMode.entries.forEach { mode ->
                        FilterChip(
                            selected = settings.themeMode == mode,
                            onClick = { onThemeChange(mode) },
                            label = { Text(mode.label) }
                        )
                    }
                }
            }

            // Section 5: Library & Backup
            SettingsSectionCard(
                icon = Icons.Filled.Storage,
                title = "Library & Backup",
                subtitle = "Refresh, re-group, or back up your people data"
            ) {
                ActionButtonRow(
                    label = "Refresh Library",
                    hint = "Checks phone storage for newly added or deleted photos.",
                    buttonText = "Refresh",
                    onClick = {
                        onSyncMediaStore()
                        onDismiss()
                    }
                )
                ActionButtonRow(
                    label = "Re-group Faces",
                    hint = "Re-runs clustering with current strictness. Keeps scanned faces.",
                    icon = Icons.Filled.Refresh,
                    buttonText = "Re-group",
                    onClick = {
                        onReclusterAll()
                        onDismiss()
                    }
                )
                ActionButtonRow(
                    label = "Rescan All Photos",
                    hint = "Resets scan progress for all models and restarts from scratch.",
                    isWarning = true,
                    buttonText = "Rescan",
                    onClick = { showRescanConfirm = true }
                )
                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    OutlinedButton(
                        onClick = {
                            onExportBackup()
                            onDismiss()
                        },
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        Text("Export Backup")
                    }
                    OutlinedButton(
                        onClick = {
                            onImportBackup()
                            onDismiss()
                        },
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        Text("Import Backup")
                    }
                }
                Text(
                    text = "Backup saves your names, merges, and face groups to a file you can restore later.",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }

    pendingMatcherSwitch?.let { target ->
        val targetName = if (target == RecognizerProfile.FAST_MBF) "Fast Matcher (w600k_mbf · v3)" else "Max Accuracy (AdaFace · v2)"
        AlertDialog(
            onDismissRequest = { pendingMatcherSwitch = null },
            title = { Text("Switch face matcher?") },
            text = {
                Text("Switching to $targetName displays that model's separate index. Your current model's people stay safe and won't be deleted, though you may need to tap Scan if this model has pending photos.")
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        pendingMatcherSwitch = null
                        onRecognizerProfileChange(target)
                    }
                ) {
                    Text("Switch")
                }
            },
            dismissButton = {
                TextButton(onClick = { pendingMatcherSwitch = null }) {
                    Text("Cancel")
                }
            }
        )
    }

    if (showRescanConfirm) {
        AlertDialog(
            onDismissRequest = { showRescanConfirm = false },
            title = { Text("Rescan all photos?") },
            text = {
                Text("This resets face scan progress for all models (Fast MBF & AdaFace) and restarts scanning every photo from scratch. Your existing names and manual tags are preserved when re-scanned.")
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        showRescanConfirm = false
                        onRescanAll()
                        onDismiss()
                    },
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                ) {
                    Text("Rescan All")
                }
            },
            dismissButton = {
                TextButton(onClick = { showRescanConfirm = false }) {
                    Text("Cancel")
                }
            }
        )
    }
}

@Composable
private fun SettingsSectionCard(
    icon: ImageVector,
    title: String,
    subtitle: String,
    content: @Composable ColumnScope.() -> Unit
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.42f),
        modifier = Modifier
            .fillMaxWidth()
            .border(
                width = 0.75.dp,
                color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.6f),
                shape = RoundedCornerShape(18.dp)
            )
    ) {
        Column(
            verticalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.padding(14.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier
                        .size(34.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f))
                ) {
                    Icon(
                        imageVector = icon,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(18.dp)
                    )
                }
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = title,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold
                    )
                    Text(
                        text = subtitle,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
            content()
        }
    }
}

@Composable
private fun OptionChoiceCard(
    title: String,
    badge: String?,
    subtitle: String,
    selected: Boolean,
    onClick: () -> Unit
) {
    val bgColor = if (selected) {
        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.72f)
    } else {
        MaterialTheme.colorScheme.surface
    }
    val borderColor = if (selected) {
        MaterialTheme.colorScheme.primary
    } else {
        MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.7f)
    }
    Surface(
        shape = RoundedCornerShape(13.dp),
        color = bgColor,
        modifier = Modifier
            .fillMaxWidth()
            .border(
                width = if (selected) 1.5.dp else 0.75.dp,
                color = borderColor,
                shape = RoundedCornerShape(13.dp)
            )
            .clip(RoundedCornerShape(13.dp))
            .clickable(onClick = onClick)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp)
        ) {
            Icon(
                imageVector = if (selected) Icons.Filled.CheckCircle else Icons.Filled.RadioButtonUnchecked,
                contentDescription = null,
                tint = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.size(20.dp)
            )
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = title,
                        style = MaterialTheme.typography.bodyMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.weight(1f, fill = false)
                    )
                    if (!badge.isNullOrBlank()) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = if (badge == "Recommended") {
                                MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                            } else {
                                MaterialTheme.colorScheme.surfaceVariant
                            }
                        ) {
                            Text(
                                text = badge,
                                style = MaterialTheme.typography.labelSmall,
                                color = if (badge == "Recommended") {
                                    MaterialTheme.colorScheme.primary
                                } else {
                                    MaterialTheme.colorScheme.onSurfaceVariant
                                },
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 1.dp)
                            )
                        }
                    }
                }
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = if (selected) {
                        MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.85f)
                    } else {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    }
                )
            }
        }
    }
}

@Composable
private fun InfoNoteBanner(text: String) {
    Surface(
        shape = RoundedCornerShape(12.dp),
        color = MaterialTheme.colorScheme.surface.copy(alpha = 0.8f),
        modifier = Modifier
            .fillMaxWidth()
            .border(
                width = 0.75.dp,
                color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.6f),
                shape = RoundedCornerShape(12.dp)
            )
    ) {
        Row(
            verticalAlignment = Alignment.Top,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp)
        ) {
            Icon(
                imageVector = Icons.Filled.Info,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier
                    .padding(top = 1.dp)
                    .size(16.dp)
            )
            Text(
                text = text,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}

@Composable
private fun ActionButtonRow(
    label: String,
    hint: String,
    icon: ImageVector? = null,
    isWarning: Boolean = false,
    buttonText: String = if (isWarning) "Rescan" else "Run",
    onClick: () -> Unit
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(end = 10.dp)
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.Medium,
                color = if (isWarning) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = hint,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        OutlinedButton(
            onClick = onClick,
            shape = RoundedCornerShape(12.dp),
            colors = if (isWarning) {
                ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error)
            } else {
                ButtonDefaults.outlinedButtonColors()
            }
        ) {
            if (icon != null) {
                Icon(icon, contentDescription = null, modifier = Modifier.size(15.dp))
                Spacer(modifier = Modifier.width(4.dp))
            }
            Text(buttonText)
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
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .clickable { onCheckedChange(!checked) }
            .padding(vertical = 2.dp)
    ) {
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(end = 12.dp),
            verticalArrangement = Arrangement.spacedBy(1.dp)
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.Medium
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}
