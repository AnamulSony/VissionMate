package com.aroundme.app.vision

import kotlinx.coroutines.async
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * The arbiter's core invariant on the 8 GB device: the DESCRIBE and NAVIGATE
 * stacks are never resident together. Fake engines assert it at load time.
 */
class ModelArbiterTest {

    private class FakeEngine(
        override val feature: Feature,
        override val releaseOnExit: Boolean = false,
        private val all: MutableMap<Feature, FakeEngine>,
        private val failOnLoad: Boolean = false,
    ) : VisionEngine {
        var loadCount = 0
        var unloadCount = 0
        private var loaded = false
        override val isLoaded get() = loaded

        override suspend fun load() {
            if (feature == Feature.DESCRIBE) {
                check(all[Feature.NAVIGATE]?.isLoaded != true) { "DESCRIBE loaded while NAVIGATE resident" }
            }
            if (feature == Feature.NAVIGATE) {
                check(all[Feature.DESCRIBE]?.isLoaded != true) { "NAVIGATE loaded while DESCRIBE resident" }
            }
            if (failOnLoad) error("boom")
            loaded = true
            loadCount++
        }

        override suspend fun unload() {
            loaded = false
            unloadCount++
        }
    }

    private fun engines(navFails: Boolean = false): Map<Feature, FakeEngine> {
        val map = mutableMapOf<Feature, FakeEngine>()
        map[Feature.OCR] = FakeEngine(Feature.OCR, all = map)
        map[Feature.DESCRIBE] = FakeEngine(Feature.DESCRIBE, all = map)
        map[Feature.NAVIGATE] = FakeEngine(Feature.NAVIGATE, releaseOnExit = true, all = map, failOnLoad = navFails)
        return map
    }

    @Test
    fun `describe stays resident between requests`() = runTest {
        val engines = engines()
        val arbiter = ModelArbiter(engines)
        arbiter.use(Feature.DESCRIBE) { }
        arbiter.use(Feature.DESCRIBE) { }
        assertTrue(engines.getValue(Feature.DESCRIBE).isLoaded)
        assertEquals(1, engines.getValue(Feature.DESCRIBE).loadCount)
    }

    @Test
    fun `switching to navigate evicts describe first`() = runTest {
        val engines = engines()
        val arbiter = ModelArbiter(engines)
        arbiter.use(Feature.DESCRIBE) { }
        arbiter.use(Feature.NAVIGATE) {
            // FakeEngine.load() would have thrown if DESCRIBE were still resident.
            assertFalse(engines.getValue(Feature.DESCRIBE).isLoaded)
        }
        assertEquals(1, engines.getValue(Feature.DESCRIBE).unloadCount)
    }

    @Test
    fun `navigate is unloaded as soon as its session ends`() = runTest {
        val engines = engines()
        val arbiter = ModelArbiter(engines)
        arbiter.use(Feature.NAVIGATE) {
            assertTrue(engines.getValue(Feature.NAVIGATE).isLoaded)
        }
        assertFalse(engines.getValue(Feature.NAVIGATE).isLoaded)
    }

    @Test
    fun `ocr coexists with describe`() = runTest {
        val engines = engines()
        val arbiter = ModelArbiter(engines)
        arbiter.use(Feature.DESCRIBE) { }
        arbiter.use(Feature.OCR) { }
        assertTrue(engines.getValue(Feature.DESCRIBE).isLoaded)
        assertTrue(engines.getValue(Feature.OCR).isLoaded)
        assertEquals(0, engines.getValue(Feature.DESCRIBE).unloadCount)
    }

    @Test
    fun `load failure resets to idle and propagates`() = runTest {
        val engines = engines(navFails = true)
        val arbiter = ModelArbiter(engines)
        try {
            arbiter.use(Feature.NAVIGATE) { fail("block must not run") }
            fail("expected exception")
        } catch (e: IllegalStateException) {
            assertEquals("boom", e.message)
        }
        assertEquals(ModelArbiter.State.Idle, arbiter.state.value)
        assertFalse(engines.getValue(Feature.NAVIGATE).isLoaded)
    }

    @Test
    fun `concurrent use is serialized by the mutex`() = runTest {
        val engines = engines()
        val arbiter = ModelArbiter(engines)
        var inside = 0
        var maxInside = 0
        val jobs = (1..8).map { i ->
            async {
                val feature = if (i % 2 == 0) Feature.DESCRIBE else Feature.NAVIGATE
                arbiter.use(feature) {
                    inside++
                    maxInside = maxOf(maxInside, inside)
                    inside--
                }
            }
        }
        jobs.forEach { it.await() }
        assertEquals(1, maxInside)
    }
}
