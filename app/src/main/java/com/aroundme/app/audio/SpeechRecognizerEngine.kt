package com.aroundme.app.audio

/**
 * Abstraction over STT so the implementation can be swapped (e.g. Whisper / cloud ASR).
 */
interface SpeechRecognizerEngine {
    fun startListening(onResult: (String) -> Unit, onError: (String) -> Unit)
    fun stopListening()
    fun destroy()
}
