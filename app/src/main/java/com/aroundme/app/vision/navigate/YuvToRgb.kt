package com.aroundme.app.vision.navigate

import android.media.Image
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Stride-aware YUV_420_888 → letterboxed float NHWC model input, no
 * intermediate Bitmap. Nearest-neighbor sampling + BT.601 conversion runs in a
 * few milliseconds at 640×480. Buffers are reused across frames — single
 * consumer (the nav loop thread) only.
 *
 * ARCore CPU images arrive in sensor orientation (landscape). The app is
 * locked portrait and back-camera sensors are mounted at 90°, so the image is
 * rotated 90° clockwise while sampling: YOLO then sees upright people/objects
 * and box left/right matches what is physically left/right of the user.
 * Detections come out in PORTRAIT pixels (srcWidth = sensor height); use
 * [portraitToSensor] before sampling the (sensor-aligned) depth image.
 */
class YuvToRgb(private val inputSize: Int) {

    private val inputBytes: ByteBuffer = ByteBuffer
        .allocateDirect(inputSize * inputSize * 3 * 4)
        .order(ByteOrder.nativeOrder())
    private val inputFloats: FloatBuffer = inputBytes.asFloatBuffer()

    private var yBytes = ByteArray(0)
    private var uBytes = ByteArray(0)
    private var vBytes = ByteArray(0)

    /**
     * Returns the reused input buffer (rewound, NHWC floats in 0..1) and the
     * letterbox mapping in PORTRAIT coordinates. Buffer contents are valid
     * until the next call.
     */
    fun convert(image: Image): Pair<ByteBuffer, Letterbox> {
        val sensorW = image.width
        val sensorH = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        yBytes = copyPlane(yPlane.buffer, yBytes)
        uBytes = copyPlane(uPlane.buffer, uBytes)
        vBytes = copyPlane(vPlane.buffer, vBytes)
        val yRow = yPlane.rowStride
        val uvRow = uPlane.rowStride
        val uvPix = uPlane.pixelStride

        // Portrait dims after the 90° CW rotation.
        val srcW = sensorH
        val srcH = sensorW
        val scale = minOf(inputSize / srcW.toFloat(), inputSize / srcH.toFloat())
        val scaledW = Math.round(srcW * scale)
        val scaledH = Math.round(srcH * scale)
        val padX = (inputSize - scaledW) / 2f
        val padY = (inputSize - scaledH) / 2f
        val padXi = padX.toInt()
        val padYi = padY.toInt()

        inputFloats.rewind()
        for (ty in 0 until inputSize) {
            val ry = ((ty - padYi) / scale).toInt()
            val insideY = ty >= padYi && ty < padYi + scaledH && ry in 0 until srcH
            for (tx in 0 until inputSize) {
                if (!insideY || tx < padXi || tx >= padXi + scaledW) {
                    inputFloats.put(PAD_VALUE)
                    inputFloats.put(PAD_VALUE)
                    inputFloats.put(PAD_VALUE)
                    continue
                }
                val rx = ((tx - padXi) / scale).toInt().coerceIn(0, srcW - 1)
                // Portrait (rx, ry) → sensor pixel for a 90° CW rotation.
                val sx = ry.coerceIn(0, sensorW - 1)
                val sy = (sensorH - 1 - rx).coerceIn(0, sensorH - 1)
                val y = (yBytes[sy * yRow + sx].toInt() and 0xFF).toFloat()
                val uvIndex = (sy shr 1) * uvRow + (sx shr 1) * uvPix
                val u = (uBytes[uvIndex].toInt() and 0xFF) - 128f
                val v = (vBytes[uvIndex].toInt() and 0xFF) - 128f
                inputFloats.put(clamp01((y + 1.402f * v) / 255f))
                inputFloats.put(clamp01((y - 0.344f * u - 0.714f * v) / 255f))
                inputFloats.put(clamp01((y + 1.772f * u) / 255f))
            }
        }
        inputBytes.rewind()
        return inputBytes to Letterbox(scale, padX, padY, srcW, srcH)
    }

    private fun copyPlane(src: ByteBuffer, reuse: ByteArray): ByteArray {
        src.rewind()
        val out = if (reuse.size >= src.remaining()) reuse else ByteArray(src.remaining())
        src.get(out, 0, src.remaining())
        return out
    }

    private fun clamp01(v: Float): Float = if (v < 0f) 0f else if (v > 1f) 1f else v

    companion object {
        // Ultralytics letterbox padding is gray 114/255.
        private const val PAD_VALUE = 114f / 255f

        /**
         * Map a portrait-space rect back to sensor-image pixels (inverse of the
         * 90° CW rotation). [sensorH] is the sensor image height (= portrait width).
         */
        fun portraitToSensor(
            x1: Float, y1: Float, x2: Float, y2: Float, sensorH: Int,
        ): FloatArray = floatArrayOf(
            y1,                       // sensor left
            sensorH - 1f - x2,        // sensor top
            y2,                       // sensor right
            sensorH - 1f - x1,        // sensor bottom
        )
    }
}
