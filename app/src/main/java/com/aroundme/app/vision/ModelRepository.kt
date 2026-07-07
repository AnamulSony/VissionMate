package com.aroundme.app.vision

import android.content.Context
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

/**
 * Resolves and downloads model weights. YOLO ships in assets (small); the
 * Florence-2 int8 ONNX set (~275 MB) is fetched on first use into
 * filesDir/models/florence2/ with resume support and SHA-256 verification.
 *
 * A manifest.json records what is installed so fine-tuned weights can later be
 * swapped by changing the pinned file list, without any app-code changes.
 */
class ModelRepository(context: Context) {

    data class ModelFile(
        val remotePath: String,
        val localName: String,
        val sizeBytes: Long,
        val sha256: String?, // null for small non-LFS files (size check only)
    )

    private val baseDir = File(context.filesDir, "models")
    private val client = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .build()

    fun florenceDir(): File = File(baseDir, "florence2")

    fun isFlorenceReady(): Boolean = FLORENCE_FILES.all { spec ->
        val f = File(florenceDir(), spec.localName)
        f.exists() && f.length() == spec.sizeBytes
    }

    /**
     * Ensure all Florence-2 files are present and verified. [onProgress] receives
     * overall percent (0–100) across all files, including already-present bytes.
     */
    suspend fun ensureFlorenceModel(onProgress: (Int) -> Unit = {}) {
        if (isFlorenceReady()) return
        withContext(Dispatchers.IO) {
            val dir = florenceDir().apply { mkdirs() }
            val totalBytes = FLORENCE_FILES.sumOf { it.sizeBytes }
            var doneBytes = FLORENCE_FILES.sumOf { spec ->
                val f = File(dir, spec.localName)
                if (f.exists() && f.length() == spec.sizeBytes) spec.sizeBytes else 0L
            }
            var lastPercent = -1
            fun report(extra: Long) {
                val percent = (((doneBytes + extra) * 100) / totalBytes).toInt().coerceIn(0, 100)
                if (percent != lastPercent) {
                    lastPercent = percent
                    onProgress(percent)
                }
            }
            report(0)
            for (spec in FLORENCE_FILES) {
                val target = File(dir, spec.localName)
                if (target.exists() && target.length() == spec.sizeBytes) continue
                // Mobile networks drop mid-transfer; the .part file resumes via
                // Range, so retrying is cheap.
                var attempt = 0
                while (true) {
                    try {
                        downloadFile(spec, target) { transferred -> report(transferred) }
                        break
                    } catch (e: IOException) {
                        if (++attempt >= MAX_ATTEMPTS_PER_FILE) throw e
                        Log.w(TAG, "Retrying ${spec.localName} (attempt ${attempt + 1})", e)
                        delay(RETRY_BACKOFF_MS * attempt)
                    }
                }
                doneBytes += spec.sizeBytes
                report(0)
            }
            writeManifest(dir)
        }
    }

    private fun downloadFile(spec: ModelFile, target: File, onBytes: (Long) -> Unit) {
        val part = File(target.parentFile, "${target.name}.part")
        var existing = if (part.exists()) part.length() else 0L
        if (existing > spec.sizeBytes) {
            part.delete()
            existing = 0L
        }
        val request = Request.Builder()
            .url(BASE_URL + spec.remotePath)
            .apply { if (existing > 0) header("Range", "bytes=$existing-") }
            .build()
        client.newCall(request).execute().use { response ->
            val resuming = existing > 0 && response.code == 206
            if (!response.isSuccessful) {
                throw IOException("Download failed (${response.code}) for ${spec.remotePath}")
            }
            if (existing > 0 && !resuming) {
                // Server ignored the Range header; start over.
                part.delete()
                existing = 0L
            }
            val body = response.body ?: throw IOException("Empty body for ${spec.remotePath}")
            body.byteStream().use { input ->
                java.io.FileOutputStream(part, resuming).buffered().use { output ->
                    val buffer = ByteArray(256 * 1024)
                    var transferred = if (resuming) existing else 0L
                    while (true) {
                        val read = input.read(buffer)
                        if (read < 0) break
                        output.write(buffer, 0, read)
                        transferred += read
                        onBytes(transferred)
                    }
                }
            }
        }
        if (part.length() != spec.sizeBytes) {
            throw IOException("Size mismatch for ${spec.localName}: ${part.length()} != ${spec.sizeBytes}")
        }
        if (spec.sha256 != null) {
            val actual = sha256Of(part)
            if (!actual.equals(spec.sha256, ignoreCase = true)) {
                part.delete()
                throw IOException("Checksum mismatch for ${spec.localName}")
            }
        }
        if (!part.renameTo(target)) throw IOException("Could not move ${part.name} into place")
        Log.i(TAG, "Downloaded ${spec.localName} (${spec.sizeBytes} bytes)")
    }

    private fun sha256Of(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(256 * 1024)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun writeManifest(dir: File) {
        val manifest = JSONObject()
            .put("name", "florence-2-base-ft")
            .put("variant", "int8")
            .put("source", BASE_URL)
            .put("files", JSONArray().apply {
                FLORENCE_FILES.forEach {
                    put(
                        JSONObject()
                            .put("file", it.localName)
                            .put("size", it.sizeBytes)
                            .put("sha256", it.sha256 ?: JSONObject.NULL)
                    )
                }
            })
        File(dir, "manifest.json").writeText(manifest.toString(2))
    }

    companion object {
        private const val TAG = "ModelRepository"
        private const val MAX_ATTEMPTS_PER_FILE = 4
        private const val RETRY_BACKOFF_MS = 2_000L
        private const val BASE_URL =
            "https://huggingface.co/onnx-community/Florence-2-base-ft/resolve/main/"

        // Sizes and SHA-256 pinned from the Hugging Face LFS metadata (2026-07).
        private val FLORENCE_FILES = listOf(
            ModelFile(
                "onnx/vision_encoder_int8.onnx", "vision_encoder.onnx", 93_746_478L,
                "d7876c1ab0f7ec11998942ca189e99a775c5a4a912b813c7745d0f6fa9343487"
            ),
            ModelFile(
                "onnx/embed_tokens_int8.onnx", "embed_tokens.onnx", 39_390_433L,
                "6b2258db1c8ee9b160576ccde3cd3814d83a2edaed0dd1c6ca9ff3c38fa62214"
            ),
            ModelFile(
                "onnx/encoder_model_int8.onnx", "encoder_model.onnx", 43_651_493L,
                "f4ad7a68f1fb875d3bcf735ea14a7021b7ba7e83baf7cf10289881b4ed6d9b85"
            ),
            ModelFile(
                "onnx/decoder_model_merged_int8.onnx", "decoder_model_merged.onnx", 98_177_697L,
                "f22f52f980c33df0efa15932c2f3db6d9d3595ce6387eca938b8cfe23dc4c641"
            ),
            ModelFile("tokenizer.json", "tokenizer.json", 2_297_961L, null),
        )
    }
}
