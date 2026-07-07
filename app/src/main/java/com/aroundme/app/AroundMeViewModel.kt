package com.aroundme.app

import android.app.Application
import android.content.Context
import android.graphics.Bitmap
import android.os.BatteryManager
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.viewModelScope
import com.aroundme.app.audio.AndroidSpeechRecognizer
import com.aroundme.app.audio.AndroidTtsEngine
import com.aroundme.app.audio.HapticEngine
import com.aroundme.app.audio.NavigationSoundscape
import com.aroundme.app.camera.CameraCapture
import com.aroundme.app.diagnostics.DeviceDiagnostics
import com.aroundme.app.vision.Feature
import com.aroundme.app.vision.ModelArbiter
import com.aroundme.app.vision.ModelRepository
import com.aroundme.app.vision.describe.DescribeEngine
import com.aroundme.app.vision.navigate.DegradedCause
import com.aroundme.app.vision.navigate.NavigateEngine
import com.aroundme.app.vision.navigate.NavigateUnavailableException
import com.aroundme.app.vision.navigate.NavigationEvent
import com.aroundme.app.vision.navigate.NavigationPolicy
import com.aroundme.app.vision.ocr.MlKitOcrEngine
import java.lang.ref.WeakReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

enum class AppState {
    IDLE,
    LISTENING,
    CAPTURING,
    ANALYZING,
    NAVIGATING,
    SPEAKING,
    PERMISSION_NEEDED,
    ERROR
}

data class UiState(
    val appState: AppState = AppState.IDLE,
    val captionText: String = "",
    val modeHint: String = "Tap · Describe   Double-tap · Read text   Hold · Navigate   Tap again · Stop",
    val permissionsGranted: Boolean = false
)

class AroundMeViewModel(application: Application) : AndroidViewModel(application) {

    val tts    = AndroidTtsEngine(application)
    val stt    = AndroidSpeechRecognizer(application)
    val camera = CameraCapture(application)
    private val haptic = HapticEngine(application)

    // ── On-device vision stack ────────────────────────────────────────────────
    private val modelRepository = ModelRepository(application)
    private val ocrEngine       = MlKitOcrEngine()
    private val describeEngine  = DescribeEngine(modelRepository)
    private val navigateEngine  = NavigateEngine(application)
    private val arbiter = ModelArbiter(
        mapOf(
            Feature.OCR to ocrEngine,
            Feature.DESCRIBE to describeEngine,
            Feature.NAVIGATE to navigateEngine,
        )
    )
    private val navPolicy  = NavigationPolicy()
    private val soundscape = NavigationSoundscape(application, tts)

    /** Last captured frame, kept so follow-up questions can be grounded in it. */
    private var lastCapturedBitmap: Bitmap? = null

    private val _uiState = MutableStateFlow(UiState())
    val uiState: StateFlow<UiState> = _uiState.asStateFlow()

    private val prefs = application.getSharedPreferences("visionmate", Context.MODE_PRIVATE)
    private val isFirstRun get() = prefs.getBoolean("first_run", true)
    private fun markFirstRunDone() = prefs.edit().putBoolean("first_run", false).apply()

    private var lifecycleOwnerRef: WeakReference<LifecycleOwner>? = null

    init {
        DeviceDiagnostics.logOnce(application)
        // First-run model download is voiced so the user isn't left in silence.
        var lastQuarter = -1
        describeEngine.onDownloadProgress = { percent ->
            val quarter = (percent / 25).coerceAtMost(3)
            if (quarter != lastQuarter) {
                lastQuarter = quarter
                val phrase = when (quarter) {
                    0 -> "Downloading the description model. This happens only once and may take a few minutes."
                    3 -> "Download almost done."
                    else -> "Download ${quarter * 25} percent."
                }
                speak(phrase, interrupt = false)
            }
        }
        viewModelScope.launch {
            arbiter.state.collect { state ->
                if (state is ModelArbiter.State.Switching) speak("One moment.", interrupt = false)
            }
        }
    }

    // ── Permission lifecycle ───────────────────────────────────────────────────

    fun onPermissionsGranted(lifecycleOwner: LifecycleOwner? = null) {
        lifecycleOwner?.let {
            lifecycleOwnerRef = WeakReference(it)
            camera.bindCapture(it)
        }
        _uiState.value = _uiState.value.copy(permissionsGranted = true, appState = AppState.IDLE)
        viewModelScope.launch {
            delay(800)
            if (isFirstRun) runOnboarding() else greet()
        }
    }

    fun onPermissionsDenied() {
        setState(AppState.PERMISSION_NEEDED, "Camera and microphone access needed.")
        speak("Camera and microphone access is needed to use VisionMate. Please allow access in Settings.")
    }

    // ── Onboarding ────────────────────────────────────────────────────────────

    private fun runOnboarding() {
        speak(
            "Welcome to VisionMate. I help you understand your surroundings. " +
            "Tap once to describe the scene. Double tap to read text. " +
            "Press and hold to start navigation, then tap once to stop it.",
            afterSpeak = {
                markFirstRunDone()
                speak("Ready. Tap the screen to get started.", afterSpeak = { setState(AppState.IDLE, "") })
            }
        )
    }

    private fun greet() {
        speak("VisionMate ready. Tap to describe, double tap to read text, hold to navigate.",
            afterSpeak = { setState(AppState.IDLE, "") })
    }

    // ── Three core actions ────────────────────────────────────────────────────

    fun onDescribe() {
        if (isBusy()) return
        runCapture("Describing surroundings") { bmp ->
            lastCapturedBitmap = bmp
            haptic.resultReady()
            if (!describeEngine.isLoaded && !modelRepository.isFlorenceReady()) {
                setState(AppState.ANALYZING, "Downloading description model...")
            }
            val result = arbiter.use(Feature.DESCRIBE) { (it as DescribeEngine).describe(bmp) }
            speakResult(result)
        }
    }

    fun onReadText() {
        if (isBusy()) return
        // OCR needs resolution: small print vanishes below ~2048 px.
        runCapture("Reading text", maxDimension = 2048) { bmp ->
            lastCapturedBitmap = bmp
            haptic.resultReady()
            val result = arbiter.use(Feature.OCR) { (it as MlKitOcrEngine).readText(bmp) }
            speakResult(result)
        }
    }

    /**
     * Follow-up question answered against the last captured frame. Keyword
     * routing only (no free-form VQA on-device): "read/text/..." → OCR,
     * "more/detail/..." → longer caption, anything else → honest fallback plus
     * the longer caption.
     */
    fun onFollowUpQuestion(question: String) {
        val bmp = lastCapturedBitmap
        if (bmp == null) {
            speakResult("I don't have a recent image yet. Say \"describe\" first, then ask your question.")
            return
        }
        if (isBusy()) return
        viewModelScope.launch {
            setState(AppState.ANALYZING, "Thinking...")
            haptic.resultReady()
            try {
                val q = question.lowercase()
                val result = when {
                    READ_WORDS.any { q.contains(it) } ->
                        arbiter.use(Feature.OCR) { (it as MlKitOcrEngine).readText(bmp) }
                    MORE_WORDS.any { q.contains(it) } ->
                        arbiter.use(Feature.DESCRIBE) { (it as DescribeEngine).describeMore(bmp) }
                    else ->
                        "I can't answer specific questions yet, but here is more detail. " +
                            arbiter.use(Feature.DESCRIBE) { (it as DescribeEngine).describeMore(bmp) }
                }
                speakResult(result)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Follow-up failed", e)
                haptic.error()
                speakResult("Sorry, that didn't work. Please try again.")
            }
        }
    }

    // ── Continuous navigation (press-and-hold) ────────────────────────────────

    private var navJob: Job? = null
    private var batteryWarned = false

    fun startContinuousNavigation() {
        if (navJob?.isActive == true) return
        tts.stop()
        navJob = viewModelScope.launch {
            setState(AppState.NAVIGATING, "Navigating...")
            haptic.captureConfirmed()
            warnLowBatteryOnce()
            speak("Starting navigation.", interrupt = true)
            soundscape.start(this)
            try {
                camera.unbind() // ARCore needs exclusive camera access
                arbiter.use(Feature.NAVIGATE) { engine ->
                    // Reaching this block means ARCore + YOLO finished loading.
                    tts.speakQueued("Navigation ready. Scanning ahead. Tap once to stop.")
                    (engine as NavigateEngine).reports().collect { event ->
                        handleNavigationEvent(event)
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: NavigateUnavailableException) {
                haptic.error()
                speakResult(e.spoken)
            } catch (e: Exception) {
                Log.e(TAG, "Navigation failed", e)
                haptic.error()
                speakResult("Navigation isn't working right now. Please try again.")
            } finally {
                soundscape.stop()
            }
        }
    }

    fun stopContinuousNavigation(announce: Boolean = true) {
        val job = navJob ?: return
        navJob = null
        viewModelScope.launch {
            job.cancelAndJoin() // arbiter's finally unloads ARCore+YOLO (NonCancellable)
            soundscape.stop()
            rebindCamera()
            tts.stop()
            setState(AppState.IDLE, "")
            if (announce) speak("Navigation stopped.")
        }
    }

    private fun handleNavigationEvent(event: NavigationEvent) {
        val out = navPolicy.onEvent(event)
        soundscape.setTarget(out.soundscape)
        when (out.haptic) {
            NavigationPolicy.HapticCue.HAZARD -> haptic.hazardDetected()
            NavigationPolicy.HapticCue.ERROR -> haptic.error()
            null -> Unit
        }
        out.speech?.let { phrase ->
            if (out.urgent) tts.speakUrgent(phrase) else tts.speakQueued(phrase)
            _uiState.value = _uiState.value.copy(captionText = phrase)
        }
        if (event is NavigationEvent.Degraded && event.cause == DegradedCause.THERMAL_CRITICAL) {
            stopContinuousNavigation(announce = false)
        }
    }

    private fun rebindCamera() {
        lifecycleOwnerRef?.get()?.let { camera.bindCapture(it) }
    }

    private fun warnLowBatteryOnce() {
        if (batteryWarned) return
        val bm = getApplication<Application>().getSystemService(BatteryManager::class.java) ?: return
        val percent = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
        if (percent in 1..14) {
            batteryWarned = true
            speak("Battery is at $percent percent. Navigation uses a lot of power.", interrupt = false)
        }
    }

    // ── Voice command routing (kept for hands-free use) ───────────────────────

    fun startListening() {
        if (!_uiState.value.permissionsGranted) return
        tts.stop()
        haptic.listeningStarted()
        setState(AppState.LISTENING, "Listening...")
        stt.startListening(
            onResult = { text -> routeVoice(text) },
            onError  = { setState(AppState.IDLE, "") }
        )
    }

    private fun routeVoice(text: String) {
        val t = text.lowercase()
        when {
            t.contains("read") || t.contains("text") || t.contains("sign") -> onReadText()
            t.contains("navigate") || t.contains("front") || t.contains("ahead") || t.contains("path") -> startContinuousNavigation()
            t.contains("describe") || t.contains("around") || t.contains("scene") -> onDescribe()
            lastCapturedBitmap != null -> onFollowUpQuestion(text)
            else -> onDescribe()
        }
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private fun isBusy(): Boolean {
        val s = _uiState.value.appState
        return s == AppState.CAPTURING || s == AppState.ANALYZING || s == AppState.NAVIGATING
    }

    private fun runCapture(
        statusText: String,
        maxDimension: Int = 1024,
        block: suspend (Bitmap) -> Unit,
    ) {
        viewModelScope.launch {
            setState(AppState.CAPTURING, statusText)
            val bmp = try {
                camera.captureFrame(maxDimension)
            } catch (e: Exception) {
                Log.e(TAG, "Capture error: ${e.message}", e)
                haptic.error()
                speakResult("Camera error. Please try again.")
                return@launch
            }
            setState(AppState.ANALYZING, statusText)
            try {
                block(bmp)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Analysis error: ${e.message}", e)
                haptic.error()
                speakResult("Sorry, that didn't work. Please try again.")
            }
        }
    }

    private fun speakResult(text: String) {
        setState(AppState.SPEAKING, text)
        speak(text, afterSpeak = { setState(AppState.IDLE, "") })
    }

    private fun setState(state: AppState, caption: String) {
        _uiState.value = _uiState.value.copy(appState = state, captionText = caption)
    }

    private fun speak(text: String, interrupt: Boolean = true, afterSpeak: (() -> Unit)? = null) {
        val onDone: (() -> Unit)? = if (afterSpeak != null) {
            { viewModelScope.launch { delay(400); afterSpeak() } }
        } else null
        tts.speak(text, interrupt, onDone)
    }

    override fun onCleared() {
        super.onCleared()
        navJob?.cancel()
        soundscape.release()
        tts.shutdown()
        stt.destroy()
        // Engine native memory is reclaimed with the process; viewModelScope is
        // already dead here so a suspend releaseAll() can't run.
    }

    companion object {
        private const val TAG = "VisionMate"
        private val READ_WORDS = listOf("read", "text", "say", "write", "written", "word", "label", "sign")
        private val MORE_WORDS = listOf("more", "detail", "describe", "else", "further", "explain")
    }
}
