package com.aroundme.app.audio

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale
import java.util.UUID

class AndroidTtsEngine(context: Context) : TextToSpeechEngine {

    override var isReady = false
        private set

    private lateinit var tts: TextToSpeech
    private val doneCallbacks = mutableMapOf<String, () -> Unit>()

    init {
        tts = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts.language = Locale.US
                isReady = true
            }
        }
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) = Unit
            override fun onDone(utteranceId: String?) {
                utteranceId?.let { doneCallbacks.remove(it)?.invoke() }
            }
            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) {
                utteranceId?.let { doneCallbacks.remove(it)?.invoke() }
            }
        })
    }

    override fun speak(text: String, interrupt: Boolean, onDone: (() -> Unit)?) {
        if (!isReady) {
            onDone?.invoke()
            return
        }
        val queueMode = if (interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        val id = UUID.randomUUID().toString()
        if (onDone != null) doneCallbacks[id] = onDone
        tts.speak(text, queueMode, null, id)
    }

    override fun stop() {
        if (isReady) tts.stop()
    }

    override fun shutdown() {
        tts.shutdown()
    }
}
