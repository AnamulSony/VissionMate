package com.aroundme.app.vision.navigate

import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.PowerManager
import android.util.Log
import com.aroundme.app.vision.Feature
import com.aroundme.app.vision.VisionEngine
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * Navigate: continuous obstacle awareness. Owns a dedicated HandlerThread that
 * holds the EGL context and paces itself on ARCore's Session.update(); every
 * Nth frame runs YUV→RGB → YOLO → depth attach and emits one NavigationEvent.
 *
 * The caller (ViewModel via ModelArbiter) must release CameraX before load()
 * — ARCore takes exclusive camera ownership — and rebind after unload().
 * releaseOnExit makes the arbiter unload as soon as the nav session ends.
 */
class NavigateEngine(private val context: Context) : VisionEngine {

    override val feature = Feature.NAVIGATE
    override val releaseOnExit = true

    private val _events = MutableSharedFlow<NavigationEvent>(
        extraBufferCapacity = 16,
        onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )

    fun reports(): Flow<NavigationEvent> = _events.asSharedFlow()

    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var egl: EglOffscreenSurface? = null
    private var arcore: ArCoreSessionManager? = null
    private var yolo: YoloDetector? = null
    private var yuv: YuvToRgb? = null
    private val depthSampler = DepthSampler()
    private var thermalListener: PowerManager.OnThermalStatusChangedListener? = null

    @Volatile
    private var running = false

    // 30 fps camera / 6 = 5 Hz inference; raised by the thermal governor.
    @Volatile
    private var inferenceEveryN = 6

    private var frameCount = 0L
    private var lastFrameTimestamp = 0L
    private var noDepthStreak = 0

    override val isLoaded: Boolean get() = running

    override suspend fun load() {
        if (running) return
        val t = HandlerThread("nav-loop").also { it.start() }
        thread = t
        handler = Handler(t.looper)
        try {
            onLoopThread {
                egl = EglOffscreenSurface().also { it.create() }
                arcore = ArCoreSessionManager(context).also { it.create(egl!!.cameraTextureId) }
                yolo = YoloDetector(context).also { it.load() }
                yuv = YuvToRgb(yolo!!.inputSize)
                arcore!!.resume()
            }
        } catch (e: Exception) {
            // The caller may already be cancelled (finger lifted during load);
            // cleanup must still run to completion.
            withContext(NonCancellable) { teardown() }
            throw e
        }
        registerThermalGovernor()
        frameCount = 0
        lastFrameTimestamp = 0
        noDepthStreak = 0
        running = true
        if (arcore?.depthSupported == false) {
            _events.tryEmit(NavigationEvent.Degraded(DegradedCause.DEPTH_UNSUPPORTED))
        }
        handler?.post(loopStep)
    }

    override suspend fun unload() {
        if (thread == null) return
        running = false
        withContext(NonCancellable) { teardown() }
    }

    private val loopStep: Runnable = object : Runnable {
        override fun run() {
            if (!running) return
            try {
                oneFrame()
            } catch (e: CameraNotAvailableException) {
                Log.e(TAG, "Camera lost mid-session", e)
                running = false
                _events.tryEmit(NavigationEvent.TrackingLost(TrackingIssue.OTHER))
                return
            } catch (e: Exception) {
                Log.e(TAG, "Frame processing failed", e)
            }
            if (running) handler?.post(this)
        }
    }

    private fun oneFrame() {
        val session = arcore?.session ?: return
        val frame = session.update() // blocks until a new camera frame, ~33 ms
        if (frame.timestamp == 0L || frame.timestamp == lastFrameTimestamp) return
        lastFrameTimestamp = frame.timestamp
        frameCount++
        if (frameCount % inferenceEveryN != 0L) return

        val camera = frame.camera
        val tracking = camera.trackingState == TrackingState.TRACKING
        if (!tracking) {
            _events.tryEmit(
                NavigationEvent.TrackingLost(mapReason(camera.trackingFailureReason))
            )
        }

        val image = try {
            frame.acquireCameraImage()
        } catch (e: NotYetAvailableException) {
            return
        }
        val sensorH = image.height
        val (input, letterbox) = try {
            yuv!!.convert(image) // rotates to portrait; boxes come out portrait
        } finally {
            image.close()
        }
        val detections = yolo!!.detect(input, letterbox)

        var corridor: Float? = null
        var distances: Map<YoloDetector.LabeledDetection, Float?> = emptyMap()
        if (tracking && arcore?.depthSupported == true) {
            val depthImage = try {
                frame.acquireDepthImage16Bits()
            } catch (e: NotYetAvailableException) {
                null
            }
            if (depthImage == null) {
                // Depth-from-motion needs parallax; a long streak with tracking
                // fine and no depth means the user is standing still.
                if (++noDepthStreak >= STATIONARY_STREAK) {
                    _events.tryEmit(NavigationEvent.DepthUnavailable)
                }
            } else {
                noDepthStreak = 0
                depthImage.use { depth ->
                    // Walking corridor: center-bottom third in portrait space.
                    val c = YuvToRgb.portraitToSensor(
                        letterbox.srcWidth / 3f, letterbox.srcHeight * 2f / 3f,
                        letterbox.srcWidth * 2f / 3f, letterbox.srcHeight - 1f,
                        sensorH,
                    )
                    corridor = depthSampler.medianDistanceM(frame, depth, c[0], c[1], c[2], c[3])
                    distances = detections.associateWith { det ->
                        // Central 50% of the box, then portrait → sensor pixels.
                        val w = det.box.x2 - det.box.x1
                        val h = det.box.y2 - det.box.y1
                        val r = YuvToRgb.portraitToSensor(
                            det.box.x1 + w * 0.25f, det.box.y1 + h * 0.25f,
                            det.box.x2 - w * 0.25f, det.box.y2 - h * 0.25f,
                            sensorH,
                        )
                        depthSampler.medianDistanceM(frame, depth, r[0], r[1], r[2], r[3])
                    }
                }
            }
        }

        val obstacles = detections.map { det ->
            Obstacle(
                label = det.label,
                severity = det.severity,
                bearing = bearingOf(det.box, letterbox.srcWidth),
                distanceM = distances[det],
                score = det.box.score,
            )
        }
        _events.tryEmit(
            NavigationEvent.Obstacles(obstacles, corridorClearM = if (tracking) corridor else null)
        )
    }

    private fun bearingOf(box: YoloDecoder.Detection, srcWidth: Int): Bearing {
        val cx = (box.x1 + box.x2) / 2f / srcWidth
        return when {
            cx < 0.38f -> Bearing.LEFT
            cx > 0.62f -> Bearing.RIGHT
            else -> Bearing.CENTER
        }
    }

    private fun mapReason(reason: TrackingFailureReason?): TrackingIssue = when (reason) {
        TrackingFailureReason.INSUFFICIENT_LIGHT -> TrackingIssue.INSUFFICIENT_LIGHT
        TrackingFailureReason.EXCESSIVE_MOTION -> TrackingIssue.EXCESSIVE_MOTION
        TrackingFailureReason.INSUFFICIENT_FEATURES -> TrackingIssue.INSUFFICIENT_FEATURES
        else -> TrackingIssue.OTHER
    }

    private fun registerThermalGovernor() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val pm = context.getSystemService(PowerManager::class.java) ?: return
        val listener = PowerManager.OnThermalStatusChangedListener { status ->
            when {
                status >= PowerManager.THERMAL_STATUS_CRITICAL -> {
                    _events.tryEmit(NavigationEvent.Degraded(DegradedCause.THERMAL_CRITICAL))
                }
                status >= PowerManager.THERMAL_STATUS_SEVERE -> {
                    inferenceEveryN = 15 // 2 Hz
                    handler?.post { runCatching { yolo?.switchToCpu() } }
                    _events.tryEmit(NavigationEvent.Degraded(DegradedCause.THERMAL_THROTTLED))
                }
                status >= PowerManager.THERMAL_STATUS_MODERATE -> {
                    inferenceEveryN = 10 // 3 Hz
                    _events.tryEmit(NavigationEvent.Degraded(DegradedCause.THERMAL_THROTTLED))
                }
                else -> inferenceEveryN = 6 // back to 5 Hz
            }
        }
        pm.addThermalStatusListener(listener)
        thermalListener = listener
    }

    private suspend fun teardown() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            thermalListener?.let {
                context.getSystemService(PowerManager::class.java)?.removeThermalStatusListener(it)
            }
        }
        thermalListener = null
        val h = handler
        if (h != null) {
            runCatching {
                onLoopThread {
                    arcore?.close() // pause → close; all Images already closed
                    arcore = null
                    yolo?.close()
                    yolo = null
                    egl?.release()
                    egl = null
                }
            }.onFailure { Log.e(TAG, "teardown failed", it) }
        }
        yuv = null
        thread?.quitSafely()
        thread = null
        handler = null
    }

    /** Run [block] on the nav HandlerThread and propagate its exceptions. */
    private suspend fun onLoopThread(block: () -> Unit) {
        val h = handler ?: error("nav thread not started")
        suspendCancellableCoroutine { cont ->
            h.post {
                try {
                    block()
                    cont.resume(Unit)
                } catch (t: Throwable) {
                    cont.resumeWithException(t)
                }
            }
        }
    }

    companion object {
        private const val TAG = "NavigateEngine"
        // ~2 s of processed frames with tracking but no depth = standing still.
        private const val STATIONARY_STREAK = 10
    }
}
