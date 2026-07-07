package com.aroundme.app.audio

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

class AndroidTtsEngine(context: Context) : TextToSpeechEngine {

    override var isReady = false
        private set

    private val _speaking = MutableStateFlow(false)
    override val speaking: StateFlow<Boolean> = _speaking.asStateFlow()

    private lateinit var tts: TextToSpeech
    private val doneCallbacks = ConcurrentHashMap<String, () -> Unit>()
    // Utterances queued (QUEUE_ADD) but not finished; speaking = pending > 0.
    private val pending = AtomicInteger(0)

    init {
        tts = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts.language = Locale.US
                isReady = true
            }
        }
        // Callbacks arrive on a TTS binder thread; state updates are thread-safe.
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {
                _speaking.value = true
            }

            override fun onDone(utteranceId: String?) = finish(utteranceId)

            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) = finish(utteranceId)

            private fun finish(utteranceId: String?) {
                if (pending.decrementAndGet() <= 0) {
                    pending.set(0)
                    _speaking.value = false
                }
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
        if (interrupt) {
            // A flush silently drops queued utterances; their onDone never fires.
            doneCallbacks.keys.filter { it != id }.forEach { doneCallbacks.remove(it) }
            pending.set(1)
        } else {
            pending.incrementAndGet()
        }
        tts.speak(text, queueMode, null, id)
    }

    override fun stop() {
        if (isReady) tts.stop()
        doneCallbacks.clear()
        pending.set(0)
        _speaking.value = false
    }

    override fun shutdown() {
        tts.shutdown()
    }
}
