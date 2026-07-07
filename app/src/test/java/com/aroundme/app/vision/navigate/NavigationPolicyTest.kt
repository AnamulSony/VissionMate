package com.aroundme.app.vision.navigate

import com.aroundme.app.vision.navigate.NavigationPolicy.DistanceBand
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class NavigationPolicyTest {

    private var now = 0L
    private fun policy() = NavigationPolicy { now }

    private fun obstacle(
        label: String = "person",
        severity: Severity = Severity.WARNING,
        bearing: Bearing = Bearing.CENTER,
        distanceM: Float? = 2.0f,
        score: Float = 0.8f,
    ) = Obstacle(label, severity, bearing, distanceM, score)

    private fun frame(vararg items: Obstacle, corridor: Float? = 3f) =
        NavigationEvent.Obstacles(items.toList(), corridor)

    // ── Distance bands ────────────────────────────────────────────────────────

    @Test
    fun `band boundaries`() {
        assertEquals(DistanceBand.UNKNOWN, NavigationPolicy.bandOf(null))
        assertEquals(DistanceBand.IMMEDIATE, NavigationPolicy.bandOf(1.19f))
        assertEquals(DistanceBand.NEAR, NavigationPolicy.bandOf(1.2f))
        assertEquals(DistanceBand.NEAR, NavigationPolicy.bandOf(2.49f))
        assertEquals(DistanceBand.MID, NavigationPolicy.bandOf(2.5f))
        assertEquals(DistanceBand.MID, NavigationPolicy.bandOf(3.99f))
        assertEquals(DistanceBand.FAR, NavigationPolicy.bandOf(4.0f))
    }

    // ── Announcements & hysteresis ────────────────────────────────────────────

    @Test
    fun `first obstacle is announced with distance and bearing`() {
        val out = policy().onEvent(frame(obstacle(distanceM = 2.0f, bearing = Bearing.LEFT)))
        assertEquals("Person, about two meters, slightly left.", out.speech)
        assertFalse(out.urgent)
        assertNotNull(out.soundscape)
    }

    @Test
    fun `same obstacle in the same band is not re-announced`() {
        val p = policy()
        assertNotNull(p.onEvent(frame(obstacle())).speech)
        now += 10_000
        assertNull(p.onEvent(frame(obstacle())).speech)
    }

    @Test
    fun `band change re-announces after the routine interval`() {
        val p = policy()
        p.onEvent(frame(obstacle(distanceM = 3.5f)))
        now += NavigationPolicy.ROUTINE_INTERVAL_MS
        val out = p.onEvent(frame(obstacle(distanceM = 2.0f)))
        assertEquals("Person, about two meters, ahead.", out.speech)
    }

    @Test
    fun `routine announcements respect the interval`() {
        val p = policy()
        p.onEvent(frame(obstacle(label = "chair", severity = Severity.INFO, distanceM = 3.5f)))
        now += 500 // well inside the 2.5 s interval
        val out = p.onEvent(frame(obstacle(label = "bench", severity = Severity.INFO, distanceM = 3.5f)))
        assertNull(out.speech)
    }

    @Test
    fun `immediate obstacle bypasses the interval and is urgent with haptic`() {
        val p = policy()
        p.onEvent(frame(obstacle(distanceM = 3.5f)))
        now += 100
        val out = p.onEvent(frame(obstacle(distanceM = 0.8f)))
        assertTrue(out.urgent)
        assertEquals(NavigationPolicy.HapticCue.HAZARD, out.haptic)
        assertEquals("Person, very close, ahead.", out.speech)
    }

    @Test
    fun `danger severity wins over nearer warning`() {
        val out = policy().onEvent(
            frame(
                obstacle(label = "person", severity = Severity.WARNING, distanceM = 1.5f),
                obstacle(label = "stairs down", severity = Severity.DANGER, distanceM = 2.2f),
            )
        )
        assertEquals("Stairs down, about two meters, ahead.", out.speech)
        assertTrue(out.urgent) // DANGER in NEAR band
    }

    @Test
    fun `unknown distance is spoken honestly`() {
        val out = policy().onEvent(frame(obstacle(distanceM = null), corridor = null))
        assertEquals("Person ahead — distance unknown.", out.speech)
        assertNull(out.soundscape) // UNKNOWN band → no cadence... FAR/UNKNOWN silent
    }

    // ── Tracking lost / dark / stationary ─────────────────────────────────────

    @Test
    fun `tracking lost announces once and silences beeps`() {
        val p = policy()
        val out = p.onEvent(NavigationEvent.TrackingLost(TrackingIssue.EXCESSIVE_MOTION))
        assertEquals(NavigationPolicy.PHRASE_TRACKING_LOST, out.speech)
        assertTrue(out.urgent)
        assertEquals(NavigationPolicy.HapticCue.ERROR, out.haptic)
        assertNull(out.soundscape)
        // Repeated tracking loss stays quiet
        assertNull(p.onEvent(NavigationEvent.TrackingLost(TrackingIssue.EXCESSIVE_MOTION)).speech)
    }

    @Test
    fun `insufficient light uses the dark phrase`() {
        val out = policy().onEvent(NavigationEvent.TrackingLost(TrackingIssue.INSUFFICIENT_LIGHT))
        assertEquals(NavigationPolicy.PHRASE_TOO_DARK, out.speech)
    }

    @Test
    fun `recovery after tracking loss re-announces the obstacle`() {
        val p = policy()
        p.onEvent(frame(obstacle()))
        now += NavigationPolicy.ROUTINE_INTERVAL_MS
        p.onEvent(NavigationEvent.TrackingLost(TrackingIssue.EXCESSIVE_MOTION))
        now += NavigationPolicy.ROUTINE_INTERVAL_MS
        assertNotNull(p.onEvent(frame(obstacle())).speech)
    }

    @Test
    fun `stationary prompt is rate limited`() {
        val p = policy()
        assertEquals(NavigationPolicy.PHRASE_NEED_MOVEMENT, p.onEvent(NavigationEvent.DepthUnavailable).speech)
        now += 1_000
        assertNull(p.onEvent(NavigationEvent.DepthUnavailable).speech)
        now += NavigationPolicy.STATIONARY_PROMPT_INTERVAL_MS
        assertEquals(NavigationPolicy.PHRASE_NEED_MOVEMENT, p.onEvent(NavigationEvent.DepthUnavailable).speech)
    }

    // ── "Clear" claims require corridor evidence ──────────────────────────────

    @Test
    fun `clear phrase requires valid corridor depth beyond four meters`() {
        val out = policy().onEvent(frame(corridor = 5.0f))
        assertEquals(NavigationPolicy.PHRASE_CLEAR, out.speech)
        assertNull(out.soundscape)
    }

    @Test
    fun `no positive phrase when corridor depth is invalid`() {
        val out = policy().onEvent(frame(corridor = null))
        assertEquals(NavigationPolicy.PHRASE_DEPTH_UNRELIABLE, out.speech)
    }

    @Test
    fun `clear phrase is not repeated immediately`() {
        val p = policy()
        p.onEvent(frame(corridor = 5.0f))
        now += 2_000
        assertNull(p.onEvent(frame(corridor = 5.0f)).speech)
        now += NavigationPolicy.CLEAR_REPEAT_INTERVAL_MS
        assertEquals(NavigationPolicy.PHRASE_CLEAR, p.onEvent(frame(corridor = 5.0f)).speech)
    }

    @Test
    fun `unnamed close corridor obstacle still beeps and speaks`() {
        val out = policy().onEvent(frame(corridor = 1.8f))
        assertEquals("Something about two meters, ahead.", out.speech)
        assertNotNull(out.soundscape)
        assertEquals(DistanceBand.NEAR, out.soundscape!!.band)
    }

    // ── Thermal ───────────────────────────────────────────────────────────────

    @Test
    fun `thermal critical is urgent, throttle announced once`() {
        val p = policy()
        val slow = p.onEvent(NavigationEvent.Degraded(DegradedCause.THERMAL_THROTTLED))
        assertEquals(NavigationPolicy.PHRASE_THERMAL_SLOW, slow.speech)
        assertNull(p.onEvent(NavigationEvent.Degraded(DegradedCause.THERMAL_THROTTLED)).speech)
        val stop = p.onEvent(NavigationEvent.Degraded(DegradedCause.THERMAL_CRITICAL))
        assertEquals(NavigationPolicy.PHRASE_THERMAL_STOP, stop.speech)
        assertTrue(stop.urgent)
    }
}
