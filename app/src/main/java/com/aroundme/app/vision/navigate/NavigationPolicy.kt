package com.aroundme.app.vision.navigate

/**
 * Pure announcement policy: NavigationEvent stream in, speech/haptics/beep
 * targets out. No Android imports so the band logic, hysteresis, and fixed
 * safety phrases are unit-testable on the JVM. The injected [clock] (millis)
 * makes rate limits deterministic in tests.
 *
 * Safety rules implemented here (phrases are fixed, do not reword casually):
 *  - never say anything positive ("no obstacles") without valid corridor depth
 *  - never quantify a distance that wasn't measured
 *  - urgent hazards bypass the routine announcement interval
 */
class NavigationPolicy(private val clock: () -> Long = System::currentTimeMillis) {

    enum class DistanceBand { IMMEDIATE, NEAR, MID, FAR, UNKNOWN }

    enum class HapticCue { HAZARD, ERROR }

    /** What the beeper should render right now; null target = silence. */
    data class SoundTarget(val band: DistanceBand, val severity: Severity, val bearing: Bearing)

    data class Output(
        val speech: String? = null,
        val urgent: Boolean = false,
        val haptic: HapticCue? = null,
        val soundscape: SoundTarget? = null,
    )

    private enum class Mode { NORMAL, TRACKING_LOST, DARK }

    private var mode = Mode.NORMAL

    // Far in the past so the very first event of each kind is never rate-limited.
    private var lastRoutineSpeechAt = Long.MIN_VALUE / 2
    private var lastAnnouncedKey: String? = null
    private var lastStationaryPromptAt = Long.MIN_VALUE / 2
    private var lastUnreliableAt = Long.MIN_VALUE / 2
    private var lastClearAt = Long.MIN_VALUE / 2
    private var wasClear = false
    private var thermalAnnounced = false

    fun onEvent(event: NavigationEvent): Output = when (event) {
        is NavigationEvent.TrackingLost -> onTrackingLost(event.reason)
        is NavigationEvent.DepthUnavailable -> onDepthUnavailable()
        is NavigationEvent.Degraded -> onDegraded(event.cause)
        is NavigationEvent.Obstacles -> onObstacles(event)
    }

    private fun onTrackingLost(reason: TrackingIssue): Output {
        val newMode = if (reason == TrackingIssue.INSUFFICIENT_LIGHT) Mode.DARK else Mode.TRACKING_LOST
        val alreadyIn = mode == newMode
        mode = newMode
        wasClear = false
        if (alreadyIn) return Output(soundscape = null)
        lastAnnouncedKey = null
        return Output(
            speech = if (newMode == Mode.DARK) PHRASE_TOO_DARK else PHRASE_TRACKING_LOST,
            urgent = true,
            haptic = HapticCue.ERROR,
            soundscape = null,
        )
    }

    private fun onDepthUnavailable(): Output {
        val now = clock()
        wasClear = false
        if (now - lastStationaryPromptAt >= STATIONARY_PROMPT_INTERVAL_MS) {
            lastStationaryPromptAt = now
            return Output(speech = PHRASE_NEED_MOVEMENT, soundscape = null)
        }
        return Output(soundscape = null)
    }

    private fun onDegraded(cause: DegradedCause): Output = when (cause) {
        DegradedCause.THERMAL_CRITICAL ->
            Output(speech = PHRASE_THERMAL_STOP, urgent = true, haptic = HapticCue.ERROR, soundscape = null)
        DegradedCause.THERMAL_THROTTLED -> {
            if (thermalAnnounced) Output() else {
                thermalAnnounced = true
                Output(speech = PHRASE_THERMAL_SLOW)
            }
        }
        DegradedCause.DEPTH_UNSUPPORTED ->
            Output(speech = PHRASE_NO_DEPTH, soundscape = null)
    }

    private fun onObstacles(event: NavigationEvent.Obstacles): Output {
        val now = clock()
        val recovering = mode != Mode.NORMAL
        mode = Mode.NORMAL

        val primary = event.items
            .maxWithOrNull(
                compareBy<Obstacle> { it.severity }
                    .thenByDescending { it.distanceM ?: Float.MAX_VALUE }
                    .thenBy { it.score }
            )
            ?: return onNothingDetected(event.corridorClearM, now)

        wasClear = false
        val band = bandOf(primary.distanceM)
        val urgent = band == DistanceBand.IMMEDIATE ||
            (band == DistanceBand.NEAR && primary.severity == Severity.DANGER)

        val key = "${primary.label}|$band"
        val shouldSpeak = (key != lastAnnouncedKey || recovering) &&
            (urgent || now - lastRoutineSpeechAt >= ROUTINE_INTERVAL_MS)
        // FAR is silent by design; UNKNOWN has no distance to pace a cadence.
        val soundscape = if (band == DistanceBand.FAR || band == DistanceBand.UNKNOWN) null
        else SoundTarget(band, primary.severity, primary.bearing)

        if (!shouldSpeak) return Output(soundscape = soundscape)
        lastAnnouncedKey = key
        lastRoutineSpeechAt = now
        return Output(
            speech = phraseFor(primary),
            urgent = urgent,
            haptic = if (urgent) HapticCue.HAZARD else null,
            soundscape = soundscape,
        )
    }

    private fun onNothingDetected(corridorClearM: Float?, now: Long): Output = when {
        corridorClearM == null -> {
            wasClear = false
            if (now - lastUnreliableAt >= UNRELIABLE_INTERVAL_MS) {
                lastUnreliableAt = now
                Output(speech = PHRASE_DEPTH_UNRELIABLE, soundscape = null)
            } else Output(soundscape = null)
        }
        corridorClearM > CLEAR_DISTANCE_M -> {
            val announce = !wasClear || now - lastClearAt >= CLEAR_REPEAT_INTERVAL_MS
            wasClear = true
            if (announce) {
                lastClearAt = now
                lastAnnouncedKey = null
                Output(speech = PHRASE_CLEAR, soundscape = null)
            } else Output(soundscape = null)
        }
        else -> {
            // Depth says something is in the corridor even though YOLO named
            // nothing — the white-cane case. Beep it; speak it when close.
            wasClear = false
            val band = bandOf(corridorClearM)
            val soundscape = if (band == DistanceBand.FAR) null
            else SoundTarget(band, Severity.INFO, Bearing.CENTER)
            val key = "corridor|$band"
            if ((band == DistanceBand.IMMEDIATE || band == DistanceBand.NEAR) &&
                key != lastAnnouncedKey && now - lastRoutineSpeechAt >= ROUTINE_INTERVAL_MS
            ) {
                lastAnnouncedKey = key
                lastRoutineSpeechAt = now
                Output(
                    speech = "Something ${distancePhrase(corridorClearM)}, ahead.",
                    urgent = band == DistanceBand.IMMEDIATE,
                    haptic = if (band == DistanceBand.IMMEDIATE) HapticCue.HAZARD else null,
                    soundscape = soundscape,
                )
            } else Output(soundscape = soundscape)
        }
    }

    private fun phraseFor(o: Obstacle): String {
        val label = o.label.replaceFirstChar { it.uppercase() }
        return if (o.distanceM == null) {
            "$label ${o.bearing.spoken} — distance unknown."
        } else {
            "$label, ${distancePhrase(o.distanceM)}, ${o.bearing.spoken}."
        }
    }

    companion object {
        const val PHRASE_TRACKING_LOST =
            "I can't measure distances right now. Hold the phone steady at chest height and walk slowly."
        const val PHRASE_TOO_DARK = "It's too dark for me to see reliably. Please be careful."
        const val PHRASE_NEED_MOVEMENT =
            "I need a little movement to judge depth. Sweep the phone slowly side to side."
        const val PHRASE_DEPTH_UNRELIABLE = "Distance readings are unreliable right now."
        const val PHRASE_CLEAR = "No obstacles detected within four meters."
        const val PHRASE_THERMAL_SLOW = "The phone is getting warm. I'm scanning a little slower."
        const val PHRASE_THERMAL_STOP =
            "The phone is overheating, so I have to stop navigation. I'm sorry. Please rest the phone."
        const val PHRASE_NO_DEPTH =
            "This phone can't measure distances, so I'll only name what I see."

        const val ROUTINE_INTERVAL_MS = 2_500L
        const val STATIONARY_PROMPT_INTERVAL_MS = 6_000L
        const val UNRELIABLE_INTERVAL_MS = 8_000L
        const val CLEAR_REPEAT_INTERVAL_MS = 10_000L
        const val CLEAR_DISTANCE_M = 4.0f

        fun bandOf(distanceM: Float?): DistanceBand = when {
            distanceM == null -> DistanceBand.UNKNOWN
            distanceM < 1.2f -> DistanceBand.IMMEDIATE
            distanceM < 2.5f -> DistanceBand.NEAR
            distanceM < 4.0f -> DistanceBand.MID
            else -> DistanceBand.FAR
        }

        fun distancePhrase(distanceM: Float): String = when {
            distanceM < 1.2f -> "very close"
            distanceM < 4.5f -> {
                when (val m = Math.round(distanceM)) {
                    1 -> "about one meter"
                    2 -> "about two meters"
                    3 -> "about three meters"
                    else -> "about $m meters"
                }
            }
            else -> "over four meters away"
        }
    }
}
