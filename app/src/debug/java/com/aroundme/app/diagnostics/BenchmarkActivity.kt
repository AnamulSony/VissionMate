package com.aroundme.app.diagnostics

import android.os.Bundle
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Debug-only benchmark entry point, deliberately NOT reachable from the
 * accessible main UI (no hidden gestures). Launch it with:
 *   adb shell am start -n com.aroundme.app/.diagnostics.BenchmarkActivity
 * Results land in logcat (VmBench) and filesDir/bench/.
 */
class BenchmarkActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val text = TextView(this).apply {
            setPadding(32, 64, 32, 64)
            textSize = 12f
            text = "Running benchmarks… YOLO CPU + GPU, then Florence if downloaded.\n" +
                "Keep the app in the foreground."
        }
        setContentView(ScrollView(this).apply { addView(text) })

        lifecycleScope.launch {
            val result = withContext(Dispatchers.Default) {
                BenchmarkRunner(applicationContext).runAll()
            }
            text.text = result.toString(2)
        }
    }
}
