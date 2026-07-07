package com.aroundme.app.vision.describe

import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Bitmap -> Florence-2 pixel_values tensor (1x3x768x768, CHW).
 * Mirrors the model's CLIPImageProcessor config: plain resize to 768x768
 * (no aspect preservation, no crop), rescale 1/255, normalize with CLIP
 * mean/std. Bilinear resize stands in for bicubic; the difference is far
 * below the int8 quantization noise floor.
 */
class FlorenceImageProcessor(private val env: OrtEnvironment) {

    fun toPixelValues(bitmap: Bitmap): OnnxTensor {
        val resized = if (bitmap.width == SIZE && bitmap.height == SIZE) bitmap
        else Bitmap.createScaledBitmap(bitmap, SIZE, SIZE, true)

        val pixels = IntArray(SIZE * SIZE)
        resized.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        if (resized !== bitmap) resized.recycle()

        val buffer = ByteBuffer.allocateDirect(3 * SIZE * SIZE * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        writeChannel(buffer, pixels, shift = 16, mean = MEAN_R, std = STD_R)
        writeChannel(buffer, pixels, shift = 8, mean = MEAN_G, std = STD_G)
        writeChannel(buffer, pixels, shift = 0, mean = MEAN_B, std = STD_B)
        buffer.rewind()
        return OnnxTensor.createTensor(env, buffer, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong()))
    }

    private fun writeChannel(out: FloatBuffer, pixels: IntArray, shift: Int, mean: Float, std: Float) {
        for (p in pixels) {
            val v = ((p shr shift) and 0xFF) / 255f
            out.put((v - mean) / std)
        }
    }

    companion object {
        const val SIZE = 768
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val STD_R = 0.229f
        private const val STD_G = 0.224f
        private const val STD_B = 0.225f
    }
}
