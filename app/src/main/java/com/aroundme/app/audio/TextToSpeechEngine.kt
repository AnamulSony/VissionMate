package com.aroundme.app.audio

import kotlinx.coroutines.flow.StateFlow

/**
 * Abstraction over TTS so the implementation can be swapped (e.g. a cloud TTS engine).
 */
interface TextToSpeechEngine {
    val isReady: Boolean

    /** True while an utterance is playing — drives the navigation beep ducking. */
    val speaking: StateFlow<Boolean>

    fun speak(text: String, interrupt: Boolean = true, onDone: (() -> Unit)? = null)

    /** Safety-critical: flushes anything queued and speaks immediately. */
    fun speakUrgent(text: String) = speak(text, interrupt = true)

    /** Routine navigation info: appended, never cuts off an urgent warning. */
    fun speakQueued(text: String) = speak(text, interrupt = false)

    fun stop()
    fun shutdown()
}
