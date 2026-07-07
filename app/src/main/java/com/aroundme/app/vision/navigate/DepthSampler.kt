package com.aroundme.app.vision.navigate

import android.media.Image
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import java.nio.ByteOrder

/**
 * Attaches metric distance to detections using ARCore's full Depth API image
 * (acquireDepthImage16Bits: all 16 bits are millimeters, 0 = invalid, no
 * confidence bits — confidence exists only in the Raw Depth API).
 *
 * Boxes are in CPU camera-image pixels; the depth image is aligned with the
 * GPU texture, so sample points go through
 * transformCoordinates2d(IMAGE_PIXELS → TEXTURE_NORMALIZED) before scaling to
 * depth-image pixels.
 */
class DepthSampler {

    private val srcPoints = FloatArray(GRID * GRID * 2)
    private val dstPoints = FloatArray(GRID * GRID * 2)
    private val samples = IntArray(GRID * GRID)

    /**
     * Median distance (meters) over an 8×8 grid inside the given SENSOR-pixel
     * rect, or null when fewer than [MIN_VALID_FRACTION] of samples carry
     * valid depth. Callers convert portrait-space boxes with
     * [YuvToRgb.portraitToSensor] first.
     */
    fun medianDistanceM(
        frame: Frame,
        depth: Image,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
    ): Float? {
        if (right <= left || bottom <= top) return null
        var i = 0
        for (gy in 0 until GRID) {
            val y = top + (bottom - top) * (gy + 0.5f) / GRID
            for (gx in 0 until GRID) {
                srcPoints[i++] = left + (right - left) * (gx + 0.5f) / GRID
                srcPoints[i++] = y
            }
        }
        frame.transformCoordinates2d(
            Coordinates2d.IMAGE_PIXELS, srcPoints,
            Coordinates2d.TEXTURE_NORMALIZED, dstPoints,
        )

        val plane = depth.planes[0]
        val buffer = plane.buffer.order(ByteOrder.nativeOrder())
        val depthW = depth.width
        val depthH = depth.height
        var valid = 0
        for (p in 0 until GRID * GRID) {
            val dx = (dstPoints[p * 2] * depthW).toInt().coerceIn(0, depthW - 1)
            val dy = (dstPoints[p * 2 + 1] * depthH).toInt().coerceIn(0, depthH - 1)
            val mm = buffer.getShort(dy * plane.rowStride + dx * plane.pixelStride)
                .toInt() and 0xFFFF
            if (mm > 0) samples[valid++] = mm
        }
        if (valid < GRID * GRID * MIN_VALID_FRACTION) return null
        val window = samples.copyOfRange(0, valid)
        window.sort()
        return window[valid / 2] / 1000f
    }

    companion object {
        private const val GRID = 8
        private const val MIN_VALID_FRACTION = 0.3f
    }
}
