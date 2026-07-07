package com.aroundme.app.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.LifecycleOwner
import kotlinx.coroutines.suspendCancellableCoroutine
import java.io.File
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class CameraCapture(private val context: Context) {

    private var imageCapture: ImageCapture? = null
    private var cameraProvider: ProcessCameraProvider? = null

    /** Bind camera with ImageCapture only — no preview surface needed. */
    fun bindCapture(lifecycleOwner: LifecycleOwner) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val provider = future.get()
            cameraProvider = provider
            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            provider.unbindAll()
            provider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                imageCapture
            )
        }, ContextCompat.getMainExecutor(context))
    }

    /**
     * Release the camera entirely. ARCore holds exclusive camera access while its
     * session is resumed, so navigation must call this (and wait for the main
     * thread to run it) before Session.resume().
     */
    suspend fun unbind() {
        val provider = cameraProvider ?: return
        suspendCancellableCoroutine { cont ->
            ContextCompat.getMainExecutor(context).execute {
                provider.unbindAll()
                imageCapture = null
                if (cont.isActive) cont.resume(Unit)
            }
        }
    }

    /** Legacy: bind with a visible PreviewView (kept for optional debug use). */
    fun bindToLifecycle(lifecycleOwner: LifecycleOwner, previewView: PreviewView) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            provider.unbindAll()
            provider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                imageCapture
            )
        }, ContextCompat.getMainExecutor(context))
    }

    /**
     * Capture a single frame and return an upright Bitmap, scaled down to
     * [maxDimension] to bound inference cost. OCR wants more pixels than the
     * VLM (which resizes to 768² anyway), so callers pick the budget.
     * Throws ImageCaptureException on failure.
     */
    suspend fun captureFrame(maxDimension: Int = 1024): Bitmap =
        suspendCancellableCoroutine { continuation ->
            val capture = imageCapture
                ?: run {
                    continuation.resumeWithException(IllegalStateException("Camera not ready"))
                    return@suspendCancellableCoroutine
                }

            val outputFile = File(context.cacheDir, "capture_${System.currentTimeMillis()}.jpg")
            val outputOptions = ImageCapture.OutputFileOptions.Builder(outputFile).build()

            capture.takePicture(
                outputOptions,
                ContextCompat.getMainExecutor(context),
                object : ImageCapture.OnImageSavedCallback {
                    override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                        try {
                            // BitmapFactory ignores EXIF orientation; without the
                            // rotation the models get sideways images (portrait
                            // photos are stored rotated 90°) and OCR falls apart.
                            val rotationDegrees = exifRotation(outputFile)
                            val bitmap = BitmapFactory.decodeFile(outputFile.absolutePath)
                            outputFile.delete() // don't persist image beyond this query
                            val upright = scaleAndRotate(bitmap, maxDimension, rotationDegrees)
                            continuation.resume(upright)
                        } catch (e: Exception) {
                            outputFile.delete()
                            continuation.resumeWithException(e)
                        }
                    }

                    override fun onError(exception: ImageCaptureException) {
                        outputFile.delete()
                        continuation.resumeWithException(exception)
                    }
                }
            )
        }

    private fun exifRotation(file: File): Float =
        when (
            ExifInterface(file.absolutePath).getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
            )
        ) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }

    private fun scaleAndRotate(bitmap: Bitmap, maxDimension: Int, degrees: Float): Bitmap {
        val w = bitmap.width
        val h = bitmap.height
        val scale = if (w <= maxDimension && h <= maxDimension) 1f
        else maxDimension.toFloat() / maxOf(w, h)
        if (scale == 1f && degrees == 0f) return bitmap
        val matrix = Matrix().apply {
            postScale(scale, scale)
            if (degrees != 0f) postRotate(degrees)
        }
        return Bitmap.createBitmap(bitmap, 0, 0, w, h, matrix, true)
    }
}
