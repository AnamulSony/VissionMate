package com.aroundme.app.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.SoundPool
import com.aroundme.app.R
import com.aroundme.app.vision.navigate.Bearing
import com.aroundme.app.vision.navigate.NavigationPolicy
import com.aroundme.app.vision.navigate.Severity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Continuous, non-intrusive audio cues during navigation:
 * cadence ← distance band, tone pitch ← severity, stereo pan ← bearing.
 * Ducks to 30% while TTS is speaking so words always win over beeps.
 */
class NavigationSoundscape(
    context: Context,
    private val tts: TextToSpeechEngine,
) {

    private val soundPool = SoundPool.Builder()
        .setMaxStreams(2)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
        )
        .build()

    private val toneInfo = soundPool.load(context, R.raw.nav_tone_info, 1)
    private val toneWarning = soundPool.load(context, R.raw.nav_tone_warning, 1)
    private val toneDanger = soundPool.load(context, R.raw.nav_tone_danger, 1)

    @Volatile
    private var target: NavigationPolicy.SoundTarget? = null
    private var beepJob: Job? = null

    fun start(scope: CoroutineScope) {
        if (beepJob?.isActive == true) return
        beepJob = scope.launch(Dispatchers.Default) {
            while (isActive) {
                val t = target
                val intervalMs = t?.let { intervalFor(it.band) }
                if (t == null || intervalMs == null) {
                    delay(IDLE_POLL_MS)
                    continue
                }
                val tone = when (t.severity) {
                    Severity.DANGER -> toneDanger
                    Severity.WARNING -> toneWarning
                    Severity.INFO -> toneInfo
                }
                val duck = if (tts.speaking.value) DUCK_VOLUME else BASE_VOLUME
                val (left, right) = when (t.bearing) {
                    Bearing.LEFT -> 1f to 0.25f
                    Bearing.CENTER -> 1f to 1f
                    Bearing.RIGHT -> 0.25f to 1f
                }
                soundPool.play(tone, left * duck, right * duck, 1, 0, 1f)
                delay(intervalMs)
            }
        }
    }

    /** Null silences the beeper (clear path, tracking lost, nav stopped). */
    fun setTarget(t: NavigationPolicy.SoundTarget?) {
        target = t
    }

    fun stop() {
        beepJob?.cancel()
        beepJob = null
        target = null
    }

    fun release() {
        stop()
        soundPool.release()
    }

    private fun intervalFor(band: NavigationPolicy.DistanceBand): Long? = when (band) {
        NavigationPolicy.DistanceBand.IMMEDIATE -> 180L
        NavigationPolicy.DistanceBand.NEAR -> 400L
        NavigationPolicy.DistanceBand.MID -> 800L
        NavigationPolicy.DistanceBand.FAR,
        NavigationPolicy.DistanceBand.UNKNOWN -> null
    }

    companion object {
        private const val IDLE_POLL_MS = 150L
        private const val BASE_VOLUME = 0.85f
        private const val DUCK_VOLUME = 0.25f
    }
}
