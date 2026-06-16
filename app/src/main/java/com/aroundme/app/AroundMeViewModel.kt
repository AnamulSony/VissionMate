package com.aroundme.app

import android.app.Application
import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.aroundme.app.audio.AndroidSpeechRecognizer
import com.aroundme.app.audio.AndroidTtsEngine
import com.aroundme.app.audio.HapticEngine
import com.aroundme.app.camera.CameraCapture
import com.aroundme.app.gemini.VisionAnalyzer
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

enum class AppState {
    IDLE,
    LISTENING,
    CAPTURING,
    ANALYZING,
    SPEAKING,
    PERMISSION_NEEDED,
    ERROR
}

data class UiState(
    val appState: AppState = AppState.IDLE,
    val captionText: String = "",
    val modeHint: String = "Tap · Describe   Double-tap · Read text   Hold · Navigate",
    val permissionsGranted: Boolean = false
)

class AroundMeViewModel(application: Application) : AndroidViewModel(application) {

    val tts    = AndroidTtsEngine(application)
    val stt    = AndroidSpeechRecognizer(application)
    val camera = CameraCapture(application)
    private val haptic  = HapticEngine(application)
    private val vision  = VisionAnalyzer()

    private val _uiState = MutableStateFlow(UiState())
    val uiState: StateFlow<UiState> = _uiState.asStateFlow()

    private val prefs = application.getSharedPreferences("visionmate", Context.MODE_PRIVATE)
    private val isFirstRun get() = prefs.getBoolean("first_run", true)
    private fun markFirstRunDone() = prefs.edit().putBoolean("first_run", false).apply()

    // ── Permission lifecycle ───────────────────────────────────────────────────

    fun onPermissionsGranted(lifecycleOwner: androidx.lifecycle.LifecycleOwner? = null) {
        lifecycleOwner?.let { camera.bindCapture(it) }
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
            "Tap once to describe the scene. Double tap to read text. Long press to check what is ahead for navigation.",
            afterSpeak = {
                markFirstRunDone()
                speak("Ready. Tap the screen to get started.", afterSpeak = { setState(AppState.IDLE, "") })
            }
        )
    }

    private fun greet() {
        speak("VisionMate ready. Tap to describe, double tap to read text, long press to navigate.",
            afterSpeak = { setState(AppState.IDLE, "") })
    }

    // ── Three core actions ────────────────────────────────────────────────────

    fun onDescribe() {
        if (!isBusy()) runCapture("Describing surroundings") { bmp ->
            haptic.resultReady()
            val result = vision.describeScene(bmp)
            speakResult(result)
        }
    }

    fun onReadText() {
        if (!isBusy()) runCapture("Reading text") { bmp ->
            haptic.resultReady()
            val result = vision.readText(bmp)
            speakResult(result)
        }
    }

    // ── Continuous navigation (press-and-hold) ────────────────────────────────

    private var navJob: Job? = null

    fun startContinuousNavigation() {
        navJob?.cancel()
        navJob = viewModelScope.launch {
            setState(AppState.ANALYZING, "Navigating...")
            while (true) {
                try {
                    val bmp = camera.captureFrame()
                    val result = vision.navigate(bmp)
                    if (result.contains("Caution", ignoreCase = true) ||
                        result.contains("Person", ignoreCase = true)) {
                        haptic.hazardDetected()
                    } else {
                        haptic.resultReady()
                    }
                    setState(AppState.SPEAKING, result)
                    suspendSpeak(result)         // wait for TTS to finish
                    delay(800)                  // brief pause before next scan
                    setState(AppState.ANALYZING, "Navigating...")
                } catch (e: Exception) {
                    break                       // CancellationException exits cleanly
                }
            }
        }
    }

    fun stopContinuousNavigation() {
        navJob?.cancel()
        navJob = null
        tts.stop()
        setState(AppState.IDLE, "")
        speak("Navigation stopped.")
    }

    private suspend fun suspendSpeak(text: String) = suspendCancellableCoroutine { cont ->
        speak(text, afterSpeak = { if (cont.isActive) cont.resume(Unit) })
        cont.invokeOnCancellation { tts.stop() }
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
            else -> onDescribe()
        }
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private fun isBusy(): Boolean {
        val s = _uiState.value.appState
        return s == AppState.CAPTURING || s == AppState.ANALYZING
    }

    private fun runCapture(statusText: String, block: suspend (Bitmap) -> Unit) {
        viewModelScope.launch {
            setState(AppState.CAPTURING, statusText)
            try {
                val bmp = camera.captureFrame()
                setState(AppState.ANALYZING, statusText)
                block(bmp)
            } catch (e: Exception) {
                Log.e("VisionMate", "Capture error: ${e.message}", e)
                haptic.error()
                speakResult("Camera error. Please try again.")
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
        tts.shutdown()
        stt.destroy()
        vision.close()
    }
}
