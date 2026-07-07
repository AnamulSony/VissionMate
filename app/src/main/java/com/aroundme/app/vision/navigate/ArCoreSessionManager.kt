package com.aroundme.app.vision.navigate

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.ar.core.ArCoreApk
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Session
import java.util.EnumSet

/**
 * Owns the headless ARCore session lifecycle: availability check, creation,
 * camera config (30 fps, small CPU image), depth config, and the strict
 * pause→close teardown ordering. All calls must come from the nav loop thread
 * (the one holding the EGL context).
 */
class ArCoreSessionManager(private val context: Context) {

    var session: Session? = null
        private set
    var depthSupported = false
        private set

    fun create(cameraTextureId: Int) {
        checkAvailability()
        val s = try {
            Session(context)
        } catch (e: Exception) {
            throw NavigateUnavailableException(
                "Navigation isn't available on this phone right now. " +
                    "Google Play Services for A R may need an update.",
            )
        }
        try {
            depthSupported = s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
            s.configure(
                Config(s).apply {
                    depthMode =
                        if (depthSupported) Config.DepthMode.AUTOMATIC else Config.DepthMode.DISABLED
                    updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                    focusMode = Config.FocusMode.AUTO
                    planeFindingMode = Config.PlaneFindingMode.DISABLED
                    lightEstimationMode = Config.LightEstimationMode.DISABLED
                }
            )
            pickCameraConfig(s)
            s.setCameraTextureName(cameraTextureId)
        } catch (e: Exception) {
            runCatching { s.close() }
            throw e
        }
        session = s
        Log.i(TAG, "ARCore session ready, depthSupported=$depthSupported")
    }

    fun resume() {
        session?.resume() // CameraNotAvailableException surfaces to the engine
    }

    /** Safe teardown: all acquired Images must be closed before calling this. */
    fun close() {
        val s = session ?: return
        session = null
        runCatching { s.pause() }.onFailure { Log.w(TAG, "pause failed", it) }
        runCatching { s.close() }.onFailure { Log.w(TAG, "close failed", it) }
    }

    private fun checkAvailability() {
        var availability = ArCoreApk.getInstance().checkAvailability(context)
        val deadline = SystemClock.elapsedRealtime() + AVAILABILITY_TIMEOUT_MS
        while (availability == ArCoreApk.Availability.UNKNOWN_CHECKING &&
            SystemClock.elapsedRealtime() < deadline
        ) {
            SystemClock.sleep(100)
            availability = ArCoreApk.getInstance().checkAvailability(context)
        }
        when (availability) {
            ArCoreApk.Availability.SUPPORTED_INSTALLED -> return
            ArCoreApk.Availability.SUPPORTED_NOT_INSTALLED,
            ArCoreApk.Availability.SUPPORTED_APK_TOO_OLD ->
                throw NavigateUnavailableException(
                    "Navigation needs Google Play Services for A R. " +
                        "Please install or update it from the Play Store, then try again.",
                )
            else ->
                throw NavigateUnavailableException(
                    "This phone doesn't support the motion tracking navigation needs.",
                )
        }
    }

    // Smallest CPU image at 30 fps keeps YUV conversion and YOLO input cheap;
    // 640×480 is the expected pick on the S22+.
    private fun pickCameraConfig(s: Session) {
        val filter = CameraConfigFilter(s)
            .setTargetFps(EnumSet.of(CameraConfig.TargetFps.TARGET_FPS_30))
        val configs = s.getSupportedCameraConfigs(filter)
            .ifEmpty { s.getSupportedCameraConfigs(CameraConfigFilter(s)) }
        if (configs.isEmpty()) return
        val best = configs.minByOrNull { it.imageSize.width * it.imageSize.height } ?: return
        s.cameraConfig = best
        Log.i(TAG, "Camera config: ${best.imageSize} @30fps")
    }

    companion object {
        private const val TAG = "ArCoreSessionMgr"
        private const val AVAILABILITY_TIMEOUT_MS = 3_000L
    }
}
