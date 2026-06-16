package com.aroundme.app.gemini

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class VisionAnalyzer {

    private val textRecognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    private val objectDetector = ObjectDetection.getClient(
        ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.SINGLE_IMAGE_MODE)
            .enableMultipleObjects()
            .enableClassification()
            .build()
    )

    private val imageLabeler = ImageLabeling.getClient(
        ImageLabelerOptions.Builder()
            .setConfidenceThreshold(0.65f)
            .build()
    )

    // ── Scene description: labels + objects combined ──────────────────────────
    suspend fun describeScene(bitmap: Bitmap): String {
        val image = InputImage.fromBitmap(bitmap, 0)

        val labels = suspendCancellableCoroutine { cont ->
            imageLabeler.process(image)
                .addOnSuccessListener { cont.resume(it) }
                .addOnFailureListener { cont.resume(emptyList()) }
        }

        val objects = suspendCancellableCoroutine { cont ->
            objectDetector.process(image)
                .addOnSuccessListener { cont.resume(it) }
                .addOnFailureListener { cont.resume(emptyList()) }
        }

        if (labels.isEmpty() && objects.isEmpty()) {
            return "I cannot make out the scene clearly. Try pointing the camera steadily at your surroundings."
        }

        val parts = mutableListOf<String>()

        // Top scene labels
        val topLabels = labels.take(4).map { it.text.lowercase() }
        if (topLabels.isNotEmpty()) {
            parts.add("This looks like ${topLabels.joinToString(", ")}")
        }

        // Detected objects with position hints
        val width = bitmap.width.toFloat()
        val objectDescs = objects.mapNotNull { obj ->
            val name = obj.labels.firstOrNull()?.text?.lowercase() ?: return@mapNotNull null
            val cx = (obj.boundingBox.left + obj.boundingBox.right) / 2f
            val position = when {
                cx < width * 0.33f -> "on your left"
                cx > width * 0.66f -> "on your right"
                else               -> "in front of you"
            }
            "$name $position"
        }
        if (objectDescs.isNotEmpty()) {
            parts.add("I can see ${objectDescs.joinToString(", ")}")
        }

        return parts.joinToString(". ") + "."
    }

    // ── Text reading ──────────────────────────────────────────────────────────
    suspend fun readText(bitmap: Bitmap): String {
        val image = InputImage.fromBitmap(bitmap, 0)
        val result = suspendCancellableCoroutine { cont ->
            textRecognizer.process(image)
                .addOnSuccessListener { cont.resume(it.text.trim()) }
                .addOnFailureListener { cont.resumeWithException(it) }
        }
        return if (result.isBlank()) {
            "No readable text found. Try holding the camera closer to the text or sign."
        } else {
            "I can read: $result"
        }
    }

    // ── Navigation: detect people + obstacles, give directions ───────────────
    suspend fun navigate(bitmap: Bitmap): String {
        val image = InputImage.fromBitmap(bitmap, 0)

        val objects = suspendCancellableCoroutine { cont ->
            objectDetector.process(image)
                .addOnSuccessListener { cont.resume(it) }
                .addOnFailureListener { cont.resume(emptyList()) }
        }

        if (objects.isEmpty()) {
            return "Path appears clear. No obstacles detected immediately ahead."
        }

        val width  = bitmap.width.toFloat()
        val height = bitmap.height.toFloat()

        val warnings = mutableListOf<String>()
        val info     = mutableListOf<String>()

        for (obj in objects) {
            val name = obj.labels.firstOrNull()?.text?.lowercase() ?: "object"
            val cx   = (obj.boundingBox.left + obj.boundingBox.right) / 2f
            val cy   = (obj.boundingBox.top  + obj.boundingBox.bottom) / 2f
            val size = (obj.boundingBox.width() * obj.boundingBox.height()) / (width * height)

            val direction = when {
                cx < width * 0.33f -> "to your left"
                cx > width * 0.66f -> "to your right"
                else               -> "directly ahead"
            }
            val distance = when {
                size > 0.25f -> "very close"
                size > 0.08f -> "nearby"
                else         -> "ahead"
            }

            val isPerson   = name.contains("person") || name.contains("human") || name.contains("face")
            val isHazard   = cy > height * 0.5f && size > 0.08f

            if (isPerson) {
                warnings.add("Person $direction, $distance")
            } else if (isHazard) {
                warnings.add("Caution: $name $direction, $distance")
            } else {
                info.add("$name $direction")
            }
        }

        val parts = mutableListOf<String>()
        if (warnings.isNotEmpty()) parts.addAll(warnings)
        if (info.isNotEmpty())     parts.add("Also: ${info.joinToString(", ")}")

        return parts.joinToString(". ") + "."
    }

    fun close() {
        textRecognizer.close()
        objectDetector.close()
        imageLabeler.close()
    }
}
