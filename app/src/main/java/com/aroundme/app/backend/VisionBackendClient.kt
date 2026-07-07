package com.aroundme.app.backend

import android.graphics.Bitmap
import android.util.Log
import com.aroundme.app.BuildConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.TimeUnit

/**
 * Talks to the self-hosted ML backend (see /server) — a small vision-language
 * model exposed over HTTP — which replaced the Gemini cloud API. Mirrors the
 * four Gemini prompt-driven features: scene description, text reading,
 * navigation hints, and follow-up Q&A grounded in the last captured frame.
 */
class VisionBackendClient(baseUrl: String = BuildConfig.ML_SERVER_URL) {

    private val baseUrl = if (baseUrl.endsWith("/")) baseUrl else "$baseUrl/"

    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS) // CPU inference can take a while
        .build()

    suspend fun describeScene(bitmap: Bitmap): String = post("describe", bitmap)
    suspend fun readText(bitmap: Bitmap): String = post("read-text", bitmap)
    suspend fun navigate(bitmap: Bitmap): String = post("navigate", bitmap)

    suspend fun ask(bitmap: Bitmap, question: String): String =
        post("ask", bitmap) { it.addFormDataPart("question", question) }

    private suspend fun post(
        path: String,
        bitmap: Bitmap,
        extra: (MultipartBody.Builder) -> MultipartBody.Builder = { it }
    ): String = withContext(Dispatchers.IO) {
        val bodyBuilder = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "image", "frame.jpg",
                bitmap.toJpegBytes().toRequestBody("image/jpeg".toMediaType())
            )
        extra(bodyBuilder)

        val request = Request.Builder()
            .url(baseUrl + path)
            .post(bodyBuilder.build())
            .build()

        try {
            client.newCall(request).execute().use { response ->
                val json = response.body?.string().orEmpty()
                if (!response.isSuccessful) {
                    Log.e("VisionBackend", "HTTP ${response.code} from $path: $json")
                    return@withContext "I'm having trouble reaching the vision service. Please try again."
                }
                JSONObject(json).optString("text", "I didn't get a clear answer. Please try again.")
            }
        } catch (e: Exception) {
            Log.e("VisionBackend", "Request to $path failed", e)
            "I can't reach the vision service. Check that the ML backend server is running and reachable."
        }
    }

    private fun Bitmap.toJpegBytes(): ByteArray =
        ByteArrayOutputStream().use { stream ->
            compress(Bitmap.CompressFormat.JPEG, 85, stream)
            stream.toByteArray()
        }

    fun close() {
        client.dispatcher.executorService.shutdown()
        client.connectionPool.evictAll()
    }
}
