package com.aroundme.app.diagnostics

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.util.Log
import com.aroundme.app.vision.ModelRepository
import com.aroundme.app.vision.describe.DescribeEngine
import com.aroundme.app.vision.navigate.Letterbox
import com.aroundme.app.vision.navigate.YoloDetector
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random
import org.json.JSONObject

/**
 * On-device benchmark that freezes the runtime defaults (delegate choice,
 * thread counts, nav fps) from measured numbers instead of estimates.
 * Emits one JSON blob to logcat (tag VmBench) and to filesDir/bench/.
 * Run via the debug-only BenchmarkActivity or the androidTest.
 */
class BenchmarkRunner(
    private val context: Context,
    private val warmupIterations: Int = 10,
    private val timedIterations: Int = 50,
) {

    suspend fun runAll(): JSONObject {
        val result = JSONObject()
        result.put("device", JSONObject(DeviceDiagnostics.collect(context).let {
            mapOf(
                "socModel" to it.socModel,
                "hardware" to it.hardware,
                "board" to it.board,
                "totalRamMb" to it.totalRamMb,
                "gpuDelegateSupported" to it.gpuDelegateSupported,
                "arCoreAvailability" to it.arCoreAvailability,
            )
        }))
        result.put("yoloCpuInt8", runCatching { yoloBenchmark(useGpu = false) }
            .getOrElse { JSONObject().put("error", it.toString()) })
        result.put("yoloGpuFp32", runCatching { yoloBenchmark(useGpu = true) }
            .getOrElse { JSONObject().put("error", it.toString()) })
        result.put("florence", runCatching { florenceBenchmark() }
            .getOrElse { JSONObject().put("error", it.toString()) })
        persist(result)
        return result
    }

    private fun yoloBenchmark(useGpu: Boolean): JSONObject {
        val detector = YoloDetector(context)
        val loadStart = System.nanoTime()
        detector.load(preferGpu = useGpu)
        val loadMs = (System.nanoTime() - loadStart) / 1_000_000
        try {
            if (useGpu && detector.backend != YoloDetector.Backend.GPU_FP32) {
                return JSONObject().put("skipped", "GPU delegate not supported on this device")
            }
            val size = detector.inputSize
            val input = ByteBuffer.allocateDirect(size * size * 3 * 4).order(ByteOrder.nativeOrder())
            val rng = Random(42)
            repeat(size * size * 3) { input.putFloat(rng.nextFloat()) }
            val letterbox = Letterbox(1f, 0f, 0f, size, size)
            val times = LongArray(timedIterations)
            repeat(warmupIterations) { detector.detect(input, letterbox) }
            for (i in 0 until timedIterations) {
                val t = System.nanoTime()
                detector.detect(input, letterbox)
                times[i] = (System.nanoTime() - t) / 1_000_000
            }
            times.sort()
            return JSONObject()
                .put("backend", detector.backend.name)
                .put("loadMs", loadMs)
                .put("medianMs", times[timedIterations / 2])
                .put("p90Ms", times[(timedIterations * 9) / 10])
                .put("p99Ms", times[minOf(timedIterations - 1, (timedIterations * 99) / 100)])
        } finally {
            detector.close()
        }
    }

    /** Only runs when the Florence weights are already downloaded. */
    private suspend fun florenceBenchmark(): JSONObject {
        val repository = ModelRepository(context)
        if (!repository.isFlorenceReady()) {
            return JSONObject().put("skipped", "Florence weights not downloaded yet")
        }
        val engine = DescribeEngine(repository)
        try {
            val loadStart = System.nanoTime()
            engine.load()
            val loadMs = (System.nanoTime() - loadStart) / 1_000_000
            val bitmap = syntheticScene()
            val runs = JSONObject()
            val iterations = 3
            var totalMs = 0L
            for (i in 0 until iterations) {
                val t = System.nanoTime()
                val caption = engine.describe(bitmap)
                val ms = (System.nanoTime() - t) / 1_000_000
                totalMs += ms
                engine.lastTimings?.let {
                    runs.put(
                        "run$i",
                        JSONObject()
                            .put("e2eMs", ms)
                            .put("visionEncodeMs", it.visionEncodeMs)
                            .put("generateMs", it.generateMs)
                            .put("caption", caption)
                    )
                }
            }
            val followT = System.nanoTime()
            engine.describeMore(bitmap)
            val followMs = (System.nanoTime() - followT) / 1_000_000
            return JSONObject()
                .put("loadMs", loadMs)
                .put("meanE2eMs", totalMs / iterations)
                .put("cachedFollowUpMs", followMs)
                .put("runs", runs)
        } finally {
            engine.unload()
        }
    }

    private fun syntheticScene(): Bitmap {
        val bmp = Bitmap.createBitmap(768, 768, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val paint = Paint()
        paint.color = 0xFF87CEEB.toInt() // sky
        canvas.drawRect(0f, 0f, 768f, 400f, paint)
        paint.color = 0xFF808080.toInt() // road
        canvas.drawRect(0f, 400f, 768f, 768f, paint)
        paint.color = 0xFF8B4513.toInt() // pole
        canvas.drawRect(350f, 200f, 420f, 620f, paint)
        return bmp
    }

    private fun persist(json: JSONObject) {
        val line = json.toString()
        Log.i(TAG, line)
        runCatching {
            val dir = File(context.filesDir, "bench").apply { mkdirs() }
            File(dir, "bench-${System.currentTimeMillis()}.json").writeText(json.toString(2))
        }.onFailure { Log.w(TAG, "could not persist benchmark", it) }
    }

    companion object {
        private const val TAG = "VmBench"
    }
}
