package com.aroundme.app.audio

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/**
 * Exact haptic patterns from the AroundMe voice experience spec.
 *
 * Pattern meanings (felt before words arrive):
 *  listeningStarted → [20ms]              faint tap — mic is open
 *  captureConfirmed → [40ms]              firm tick — command landed
 *  resultReady      → [0,30,80,30]        double-tap — answer coming
 *  error            → [0,80,60,80,60,80]  three slow buzzes — something's off
 *  hazardDetected   → [0,50,40,50,40,50]  sharp triple — danger ahead
 */
class HapticEngine(context: Context) {

    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        context.getSystemService(VibratorManager::class.java)?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Vibrator::class.java)
    }

    fun listeningStarted()  = vibrate(longArrayOf(0, 20))
    fun captureConfirmed()  = vibrate(longArrayOf(0, 40))
    fun resultReady()       = vibrate(longArrayOf(0, 30, 80, 30))
    fun error()             = vibrate(longArrayOf(0, 80, 60, 80, 60, 80))
    fun hazardDetected()    = vibrate(longArrayOf(0, 50, 40, 50, 40, 50))

    private fun vibrate(pattern: LongArray) {
        val vib = vibrator ?: return
        if (pattern.size == 2 && pattern[0] == 0L) {
            // Simple one-shot
            vib.vibrate(VibrationEffect.createOneShot(pattern[1], VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
            vib.vibrate(VibrationEffect.createWaveform(pattern, -1))
        }
    }
}
