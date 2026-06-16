package com.aroundme.app.audio

/**
 * Abstraction over TTS so the implementation can be swapped (e.g. a cloud TTS engine).
 */
interface TextToSpeechEngine {
    val isReady: Boolean
    fun speak(text: String, interrupt: Boolean = true, onDone: (() -> Unit)? = null)
    fun stop()
    fun shutdown()
}
