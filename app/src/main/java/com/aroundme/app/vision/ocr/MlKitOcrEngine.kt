package com.aroundme.app.vision.ocr

import android.graphics.Bitmap
import com.aroundme.app.vision.Feature
import com.aroundme.app.vision.VisionEngine
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * Read Aloud backend: fully on-device ML Kit Latin text recognition.
 * Works offline; nothing leaves the device.
 */
class MlKitOcrEngine : VisionEngine {

    override val feature = Feature.OCR

    private var recognizer: TextRecognizer? = null

    override val isLoaded: Boolean get() = recognizer != null

    override suspend fun load() {
        if (recognizer == null) {
            recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
        }
    }

    override suspend fun unload() {
        recognizer?.close()
        recognizer = null
    }

    /** Returns a TTS-ready sentence; never throws for "no text found". */
    suspend fun readText(bitmap: Bitmap): String {
        val recognizer = recognizer ?: error("OCR engine not loaded")
        val result = recognizer.recognize(InputImage.fromBitmap(bitmap, 0))
        val spoken = toSpokenText(result)
        return if (spoken.isBlank()) {
            "I don't see any readable text. Try moving closer or improving the light."
        } else {
            "I can read: $spoken"
        }
    }

    // Blocks arrive in reading order; join lines with commas and blocks with
    // periods so the TTS pauses naturally instead of running everything together.
    private fun toSpokenText(text: Text): String =
        text.textBlocks.joinToString(". ") { block ->
            block.lines.joinToString(", ") { it.text.trim() }
        }.trim()

    private suspend fun TextRecognizer.recognize(image: InputImage): Text =
        suspendCancellableCoroutine { cont ->
            process(image)
                .addOnSuccessListener { if (cont.isActive) cont.resume(it) }
                .addOnFailureListener { if (cont.isActive) cont.resumeWithException(it) }
        }
}
