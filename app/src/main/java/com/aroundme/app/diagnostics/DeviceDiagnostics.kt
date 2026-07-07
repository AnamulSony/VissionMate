package com.aroundme.app.diagnostics

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.util.Log
import com.google.ar.core.ArCoreApk
import org.tensorflow.lite.gpu.CompatibilityList
import java.util.concurrent.atomic.AtomicBoolean

/**
 * One-shot startup log answering the plan's open hardware questions on the
 * actual device: Exynos 2200 ("s5e9925") vs Snapdragon 8 Gen 1 ("taro"),
 * GPU-delegate verdict, ARCore availability, RAM. Read it with:
 *   adb logcat -s VmDiag
 */
object DeviceDiagnostics {

    private const val TAG = "VmDiag"
    private val logged = AtomicBoolean(false)

    data class Report(
        val socModel: String,
        val hardware: String,
        val board: String,
        val device: String,
        val totalRamMb: Long,
        val gpuDelegateSupported: Boolean,
        val arCoreAvailability: String,
    )

    fun logOnce(context: Context) {
        if (!logged.compareAndSet(false, true)) return
        runCatching { collect(context) }
            .onSuccess { Log.i(TAG, it.toString()) }
            .onFailure { Log.e(TAG, "diagnostics failed", it) }
    }

    fun collect(context: Context): Report {
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else "n/a (<API 31)"
        val memInfo = ActivityManager.MemoryInfo()
        context.getSystemService(ActivityManager::class.java)?.getMemoryInfo(memInfo)
        val gpuOk = runCatching {
            CompatibilityList().use { it.isDelegateSupportedOnThisDevice }
        }.getOrDefault(false)
        val arAvailability = runCatching {
            ArCoreApk.getInstance().checkAvailability(context).name
        }.getOrElse { "check failed: ${it.message}" }
        return Report(
            socModel = socModel,
            hardware = Build.HARDWARE,
            board = Build.BOARD,
            device = Build.DEVICE,
            totalRamMb = memInfo.totalMem / (1024 * 1024),
            gpuDelegateSupported = gpuOk,
            arCoreAvailability = arAvailability,
        )
    }
}
