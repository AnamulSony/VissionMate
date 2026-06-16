package com.aroundme.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

// ── Exact spec colors (Section 06 · Visual Design) ────────────────────────
// State backgrounds
val ScreenReady     = Color(0xFF0F1217)   // near-black  · contrast 18.8:1
val ScreenListening = Color(0xFF0B4CA8)   // blue        · contrast 8.0:1
val ScreenWorking   = Color(0xFFFFB300)   // amber       · contrast 10.2:1
val ScreenResult    = Color(0xFF0A6B30)   // green       · contrast 6.7:1
val ScreenError     = Color(0xFFA81322)   // red         · contrast 7.6:1

// Foreground paired with each bg (amber uses dark text, rest use white)
val TextOnDark      = Color.White
val TextOnAmber     = Color(0xFF1A1500)

// Misc
val ColorHazardAccent = Color(0xFFA81322)

private val SchemeColors = darkColorScheme(
    primary     = ScreenListening,
    secondary   = ScreenResult,
    error       = ScreenError,
    background  = ScreenReady,
    surface     = Color(0xFF1A1D22),
    onPrimary   = TextOnDark,
    onSecondary = TextOnDark,
    onBackground = TextOnDark,
    onSurface   = TextOnDark,
)

// Typography approximating Space Grotesk / Public Sans using system fonts.
// The large state-word weight (Bold 42sp) and caption (Normal 18sp) match spec.
private val AppTypography = Typography(
    displayLarge = TextStyle(
        fontWeight = FontWeight.Bold,
        fontSize   = 42.sp,
        lineHeight = 1.sp * 42,
        letterSpacing = 0.5.sp
    ),
    bodyLarge = TextStyle(
        fontWeight = FontWeight.Normal,
        fontSize   = 18.sp,
        lineHeight = 26.sp
    ),
    labelSmall = TextStyle(
        fontWeight = FontWeight.Normal,
        fontSize   = 13.sp,
        lineHeight = 18.sp
    ),
)

@Composable
fun VisionMateTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = SchemeColors,
        typography  = AppTypography,
        content     = content
    )
}
