@file:OptIn(androidx.compose.ui.ExperimentalComposeUiApi::class)

package com.aroundme.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.*
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import kotlinx.coroutines.withTimeoutOrNull
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.material3.Text
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.aroundme.app.ui.theme.*

private val REQUIRED_PERMISSIONS = arrayOf(
    Manifest.permission.CAMERA,
    Manifest.permission.RECORD_AUDIO
)

class MainActivity : ComponentActivity() {

    private val viewModel: AroundMeViewModel by viewModels()

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { perms ->
        if (perms.values.all { it }) viewModel.onPermissionsGranted(this)
        else viewModel.onPermissionsDenied()
    }

    // With TalkBack running, its touch exploration consumes our screen gestures,
    // so the physical volume keys become the command interface instead.
    private val talkBackActive: Boolean
        get() = getSystemService(android.view.accessibility.AccessibilityManager::class.java)
            ?.isTouchExplorationEnabled == true

    override fun onKeyDown(keyCode: Int, event: android.view.KeyEvent): Boolean {
        if (talkBackActive &&
            (keyCode == android.view.KeyEvent.KEYCODE_VOLUME_UP ||
                keyCode == android.view.KeyEvent.KEYCODE_VOLUME_DOWN)
        ) {
            event.startTracking() // enables onKeyLongPress
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onKeyLongPress(keyCode: Int, event: android.view.KeyEvent): Boolean {
        if (talkBackActive && keyCode == android.view.KeyEvent.KEYCODE_VOLUME_UP) {
            toggleNavigation()
            return true
        }
        return super.onKeyLongPress(keyCode, event)
    }

    override fun onKeyUp(keyCode: Int, event: android.view.KeyEvent): Boolean {
        if (talkBackActive && !event.isCanceled) {
            when (keyCode) {
                android.view.KeyEvent.KEYCODE_VOLUME_UP -> {
                    if (viewModel.uiState.value.appState == AppState.NAVIGATING) {
                        viewModel.stopContinuousNavigation()
                    } else {
                        viewModel.onDescribe()
                    }
                    return true
                }
                android.view.KeyEvent.KEYCODE_VOLUME_DOWN -> {
                    viewModel.onReadText()
                    return true
                }
            }
        }
        return super.onKeyUp(keyCode, event)
    }

    private fun toggleNavigation() {
        if (viewModel.uiState.value.appState == AppState.NAVIGATING) {
            viewModel.stopContinuousNavigation()
        } else {
            viewModel.startContinuousNavigation()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Blind users won't touch the screen to reset the timeout; camera and
        // navigation must survive a pocketed-arm walk.
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContent {
            VisionMateTheme {
                val uiState by viewModel.uiState.collectAsStateWithLifecycle()
                AroundMeScreen(
                    uiState         = uiState,
                    onSingleTap     = { viewModel.onDescribe() },
                    onDoubleTap     = { viewModel.onReadText() },
                    onNavigateStart = { viewModel.startContinuousNavigation() },
                    onNavigateEnd   = { viewModel.stopContinuousNavigation() }
                )
            }
        }

        val allGranted = REQUIRED_PERMISSIONS.all {
            ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED
        }
        if (allGranted) viewModel.onPermissionsGranted(this)
        else permissionLauncher.launch(REQUIRED_PERMISSIONS)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Root screen — full-bleed state color, one tap target
// ─────────────────────────────────────────────────────────────────────────────

@Composable
fun AroundMeScreen(
    uiState: UiState,
    onSingleTap: () -> Unit,
    onDoubleTap: () -> Unit,
    onNavigateStart: () -> Unit,
    onNavigateEnd: () -> Unit
) {
    val bg by animateColorAsState(
        targetValue = uiState.appState.screenBg(),
        animationSpec = tween(250),
        label = "bg"
    )
    val fg = uiState.appState.screenFg()

    // pointerInput(Unit) never restarts, so it must read the live state.
    val currentAppState by rememberUpdatedState(uiState.appState)
    val navigating = { currentAppState == AppState.NAVIGATING }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(bg)
            .semantics(mergeDescendants = true) {
                contentDescription = "VisionMate. Tap to describe. Double-tap to read text. Long press to navigate."
            }
            .pointerInput(Unit) {
                val longPressMs   = viewConfiguration.longPressTimeoutMillis
                val doubleTapMs   = viewConfiguration.doubleTapTimeoutMillis
                awaitEachGesture {
                    awaitFirstDown(requireUnconsumed = false)
                    if (navigating()) {
                        // ── Navigation is a toggle: any touch stops it ──────
                        // (holding a finger for a whole walk is not viable)
                        waitForUpOrCancellation()
                        onNavigateEnd()
                        return@awaitEachGesture
                    }
                    val firstUp = withTimeoutOrNull(longPressMs) { waitForUpOrCancellation() }
                    if (firstUp == null) {
                        // ── Long press: start continuous navigation ─────────
                        onNavigateStart()
                        waitForUpOrCancellation()   // lift finger; nav keeps running
                    } else {
                        // ── Short press: single or double tap ───────────────
                        val secondDown = withTimeoutOrNull(doubleTapMs) {
                            awaitFirstDown(requireUnconsumed = false)
                        }
                        if (secondDown != null) {
                            waitForUpOrCancellation()
                            onDoubleTap()
                        } else {
                            onSingleTap()
                        }
                    }
                }
            }
    ) {
        // ── Minimal status bar row ──────────────────────────────────────────
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 22.dp, vertical = 14.dp),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            ClockText(fg)
            BrandText(fg)
        }

        // ── Center: animation + state word + caption ────────────────────────
        Column(
            modifier = Modifier
                .align(Alignment.Center)
                .padding(horizontal = 26.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(0.dp)
        ) {
            // Animation area — always 120dp tall so layout stays stable
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier.size(120.dp)
            ) {
                when {
                    uiState.appState.showRings() -> RingAnimation(fg)
                    uiState.appState.showDots()  -> BlinkingDots(fg)
                }
            }

            Spacer(Modifier.height(16.dp))

            // Large bold state word
            Text(
                text      = uiState.appState.stateWord(),
                fontSize  = 42.sp,
                fontWeight = FontWeight.Bold,
                color     = fg,
                textAlign = TextAlign.Center,
                lineHeight = 44.sp,
                modifier  = Modifier
                    // aria-hidden equivalent — state announced via live region below
                    .semantics { invisibleToUser() }
            )

            Spacer(Modifier.height(18.dp))

            // Caption — aria-live assertive mirror of spoken output
            Text(
                text      = uiState.captionText,
                fontSize  = 18.sp,
                color     = fg.copy(alpha = 0.88f),
                textAlign = TextAlign.Center,
                lineHeight = 26.sp,
                modifier  = Modifier
                    .defaultMinSize(minHeight = 88.dp)
                    .semantics {
                        liveRegion = LiveRegionMode.Assertive
                        contentDescription = uiState.captionText
                    }
            )
        }

        // ── Bottom hint ─────────────────────────────────────────────────────
        Text(
            text      = uiState.modeHint,
            fontSize  = 13.sp,
            color     = fg.copy(alpha = 0.72f),
            textAlign = TextAlign.Center,
            modifier  = Modifier
                .align(Alignment.BottomCenter)
                .navigationBarsPadding()
                .padding(bottom = 26.dp, start = 24.dp, end = 24.dp)
                .semantics { invisibleToUser() }
        )
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Ring animation — am-ring keyframes (scale 0.55→1.9, opacity 0.9→0, 1.8s)
// Three rings offset by 1/3 period each (0 / 600ms / 1200ms)
// ─────────────────────────────────────────────────────────────────────────────

@Composable
fun RingAnimation(color: Color) {
    val transition = rememberInfiniteTransition(label = "rings")
    val progress by transition.animateFloat(
        initialValue = 0f, targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(1800, easing = LinearEasing)),
        label = "ringP"
    )

    val p0 = progress
    val p1 = (progress + 0.333f) % 1f
    val p2 = (progress + 0.667f) % 1f

    Canvas(
        modifier = Modifier
            .size(120.dp)
            .semantics { invisibleToUser() }
    ) {
        val baseR = size.minDimension / 2f
        listOf(p0, p1, p2).forEach { p ->
            val scale = 0.55f + p * (1.9f - 0.55f)
            val alpha = 0.9f * (1f - p)
            drawCircle(
                color  = color.copy(alpha = alpha),
                radius = baseR * scale,
                style  = Stroke(width = 2.dp.toPx())
            )
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Blinking dots — am-blink keyframes (opacity 0.25→1→0.25, 1s)
// Three 13dp dots, 9dp gaps, offsets 0 / 180ms / 360ms
// ─────────────────────────────────────────────────────────────────────────────

@Composable
fun BlinkingDots(color: Color) {
    val transition = rememberInfiniteTransition(label = "dots")
    val progress by transition.animateFloat(
        initialValue = 0f, targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(1000, easing = LinearEasing)),
        label = "dotP"
    )

    fun blink(p: Float): Float {
        val v = p % 1f
        return if (v < 0.5f) 0.25f + v * 2f * 0.75f   // 0.25 → 1.0
        else 1.0f - (v - 0.5f) * 2f * 0.75f             // 1.0 → 0.25
    }

    val a0 = blink(progress)
    val a1 = blink((progress + 0.18f) % 1f)
    val a2 = blink((progress + 0.36f) % 1f)

    Canvas(
        modifier = Modifier
            .size(width = 57.dp, height = 13.dp)
            .semantics { invisibleToUser() }
    ) {
        val r   = 6.5.dp.toPx()
        val gap = 9.dp.toPx()
        val cx  = size.width / 2f
        val cy  = size.height / 2f
        val step = r * 2 + gap
        listOf(a0 to cx - step, a1 to cx, a2 to cx + step).forEach { (a, x) ->
            drawCircle(color = color.copy(alpha = a), radius = r, center = Offset(x, cy))
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Small composable helpers
// ─────────────────────────────────────────────────────────────────────────────

@Composable
fun ClockText(color: Color) = Text(
    text = "9:41",
    fontSize = 12.sp,
    color = color.copy(alpha = 0.7f),
    modifier = Modifier.semantics { invisibleToUser() }
)

@Composable
fun BrandText(color: Color) = Text(
    text = "VisionMate",
    fontSize = 12.sp,
    color = color.copy(alpha = 0.7f),
    modifier = Modifier.semantics { invisibleToUser() }
)

// ─────────────────────────────────────────────────────────────────────────────
// AppState → visual spec mapping
// ─────────────────────────────────────────────────────────────────────────────

fun AppState.screenBg(): Color = when (this) {
    AppState.IDLE              -> ScreenReady
    AppState.LISTENING,
    AppState.NAVIGATING        -> ScreenListening
    AppState.CAPTURING,
    AppState.ANALYZING         -> ScreenWorking
    AppState.SPEAKING          -> ScreenResult
    AppState.ERROR,
    AppState.PERMISSION_NEEDED -> ScreenError
}

fun AppState.screenFg(): Color = when (this) {
    AppState.CAPTURING,
    AppState.ANALYZING -> TextOnAmber
    else               -> TextOnDark
}

fun AppState.stateWord(): String = when (this) {
    AppState.IDLE              -> "Ready"
    AppState.LISTENING         -> "Listening"
    AppState.NAVIGATING        -> "Navigating"
    AppState.CAPTURING,
    AppState.ANALYZING         -> "Working"
    AppState.SPEAKING          -> "Result"
    AppState.ERROR,
    AppState.PERMISSION_NEEDED -> "Error"
}

fun AppState.showRings(): Boolean =
    this == AppState.LISTENING || this == AppState.SPEAKING || this == AppState.NAVIGATING
fun AppState.showDots(): Boolean  = this == AppState.CAPTURING || this == AppState.ANALYZING
