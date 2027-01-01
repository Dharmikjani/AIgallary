package com.djgallery.app.ui.theme

import android.app.Activity
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.SideEffect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import com.djgallery.app.data.prefs.ThemeMode

val OneUiBlue = Color(0xFF3E82F7)
val OneUiBlueDark = Color(0xFF2563EB)
val OneUiHeart = Color(0xFFFF5A6E)
val OneUiGreen = Color(0xFF22C55E)
val OneUiAmber = Color(0xFFF59E0B)

private val AmoledDarkColors = darkColorScheme(
    primary = OneUiBlue,
    onPrimary = Color.White,
    primaryContainer = Color(0xFF1A2A48),
    onPrimaryContainer = Color(0xFFD6E4FF),
    secondary = Color(0xFF8AB4F8),
    onSecondary = Color(0xFF0A1E3D),
    background = Color(0xFF000000),
    onBackground = Color(0xFFF5F6FA),
    surface = Color(0xFF121216),
    onSurface = Color(0xFFF5F6FA),
    surfaceVariant = Color(0xFF1C1C22),
    onSurfaceVariant = Color(0xFFA0A4B2),
    outline = Color(0xFF2D2E38),
    outlineVariant = Color(0xFF262834),
    error = Color(0xFFFF6B6B),
    onError = Color.Black
)

private val CleanLightColors = lightColorScheme(
    primary = OneUiBlueDark,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFDBE7FF),
    onPrimaryContainer = Color(0xFF0A2351),
    secondary = OneUiBlue,
    onSecondary = Color.White,
    background = Color(0xFFF4F5F8),
    onBackground = Color(0xFF11131A),
    surface = Color(0xFFFFFFFF),
    onSurface = Color(0xFF11131A),
    surfaceVariant = Color(0xFFE9ECF2),
    onSurfaceVariant = Color(0xFF5A6070),
    outline = Color(0xFFD2D7E2),
    outlineVariant = Color(0xFFDCE1EB),
    error = Color(0xFFDC2626),
    onError = Color.White
)

private val OneUiShapes = Shapes(
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(18.dp),
    large = RoundedCornerShape(24.dp),
    extraLarge = RoundedCornerShape(28.dp)
)

private val OneUiTypography = Typography(
    headlineLarge = TextStyle(
        fontSize = 30.sp,
        fontWeight = FontWeight.Bold,
        letterSpacing = (-0.5).sp
    ),
    headlineMedium = TextStyle(
        fontSize = 24.sp,
        fontWeight = FontWeight.SemiBold,
        letterSpacing = (-0.3).sp
    ),
    titleLarge = TextStyle(
        fontSize = 20.sp,
        fontWeight = FontWeight.SemiBold
    ),
    titleMedium = TextStyle(
        fontSize = 16.sp,
        fontWeight = FontWeight.SemiBold
    ),
    bodyLarge = TextStyle(
        fontSize = 15.sp,
        fontWeight = FontWeight.Normal
    ),
    bodyMedium = TextStyle(
        fontSize = 13.sp,
        fontWeight = FontWeight.Normal
    ),
    labelMedium = TextStyle(
        fontSize = 12.sp,
        fontWeight = FontWeight.Medium
    )
)

@Composable
fun DJGalleryTheme(
    themeMode: ThemeMode,
    content: @Composable () -> Unit
) {
    val dark = when (themeMode) {
        ThemeMode.DARK -> true
        ThemeMode.LIGHT -> false
        ThemeMode.SYSTEM -> isSystemInDarkTheme()
    }
    val view = LocalView.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = (view.context as? Activity)?.window ?: return@SideEffect
            WindowCompat.getInsetsController(window, view).apply {
                isAppearanceLightStatusBars = !dark
                isAppearanceLightNavigationBars = !dark
            }
        }
    }
    MaterialTheme(
        colorScheme = if (dark) AmoledDarkColors else CleanLightColors,
        shapes = OneUiShapes,
        typography = OneUiTypography,
        content = content
    )
}
