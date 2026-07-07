package com.aroundme.app.diagnostics

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * On-device benchmark, shortened iterations. Full run: BenchmarkActivity.
 *   ./gradlew connectedDebugAndroidTest --tests "*.BenchmarkTest"
 * Results: logcat tag VmBench and filesDir/bench/.
 */
@RunWith(AndroidJUnit4::class)
class BenchmarkTest {

    @Test
    fun benchmarkYoloAndDiagnostics() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val result = runBlocking {
            BenchmarkRunner(context, warmupIterations = 3, timedIterations = 10).runAll()
        }
        assertTrue(result.has("device"))
        assertTrue(result.has("yoloCpuInt8"))
    }
}
