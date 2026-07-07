package com.aroundme.app.vision.navigate

/** Ranked so that maxBy comparisons pick the most dangerous obstacle. */
enum class Severity { INFO, WARNING, DANGER }

enum class Bearing(val spoken: String) {
    LEFT("slightly left"),
    CENTER("ahead"),
    RIGHT("slightly right"),
}

/**
 * One detected obstacle in walking space.
 * [distanceM] is null when depth was invalid for the box (or tracking is lost);
 * the policy must then speak "distance unknown", never guess.
 */
data class Obstacle(
    val label: String,
    val severity: Severity,
    val bearing: Bearing,
    val distanceM: Float?,
    val score: Float,
)

enum class TrackingIssue { INSUFFICIENT_LIGHT, EXCESSIVE_MOTION, INSUFFICIENT_FEATURES, OTHER }

enum class DegradedCause { THERMAL_THROTTLED, THERMAL_CRITICAL, DEPTH_UNSUPPORTED }

/** What the navigate loop tells the rest of the app, one event per processed frame. */
sealed class NavigationEvent {
    /**
     * Normal frame. [corridorClearM] is the median depth of the center-bottom
     * corridor (the walking path): the evidence required before any
     * "no obstacles detected" phrase. Null = depth invalid/unreliable.
     */
    data class Obstacles(
        val items: List<Obstacle>,
        val corridorClearM: Float?,
    ) : NavigationEvent()

    data class TrackingLost(val reason: TrackingIssue) : NavigationEvent()

    /** Tracking is fine but depth needs parallax (user standing still). */
    data object DepthUnavailable : NavigationEvent()

    data class Degraded(val cause: DegradedCause) : NavigationEvent()
}

/** Thrown by the navigate stack when ARCore cannot run; [spoken] goes to TTS. */
class NavigateUnavailableException(val spoken: String) : Exception(spoken)
