package com.aroundme.app.vision.describe

import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.aroundme.app.vision.Feature
import com.aroundme.app.vision.ModelRepository
import com.aroundme.app.vision.VisionEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Describe the Scene: Florence-2-base-ft int8 via ONNX Runtime, CPU EP.
 * Four sessions (vision encoder, token embedding, text encoder, merged decoder).
 * The vision-encoder output of the last frame is cached so "tell me more"
 * skips the most expensive stage.
 */
class DescribeEngine(private val repository: ModelRepository) : VisionEngine {

    override val feature = Feature.DESCRIBE

    /** Set by the ViewModel to voice first-run download progress. */
    var onDownloadProgress: ((Int) -> Unit)? = null

    /** Stage timings of the most recent describe()/describeMore(), for benchmarks. */
    data class Timings(val visionEncodeMs: Long, val generateMs: Long)

    var lastTimings: Timings? = null
        private set

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var visionSession: OrtSession? = null
    private var embedSession: OrtSession? = null
    private var encoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    private var tokenizer: FlorenceTokenizer? = null
    private var generator: FlorenceGenerator? = null
    private var imageProcessor: FlorenceImageProcessor? = null

    private var cachedVisionFeatures: FloatArray? = null

    override val isLoaded: Boolean get() = decoderSession != null

    override suspend fun load() {
        if (isLoaded) return
        withContext(Dispatchers.IO) {
            repository.ensureFlorenceModel { percent -> onDownloadProgress?.invoke(percent) }
            val dir = repository.florenceDir()
            visionSession = createSession(File(dir, "vision_encoder.onnx"))
            embedSession = createSession(File(dir, "embed_tokens.onnx"))
            encoderSession = createSession(File(dir, "encoder_model.onnx"))
            decoderSession = createSession(File(dir, "decoder_model_merged.onnx"))
            tokenizer = FlorenceTokenizer.load(File(dir, "tokenizer.json"))
            imageProcessor = FlorenceImageProcessor(env)
            generator = FlorenceGenerator(env, embedSession!!, decoderSession!!, tokenizer!!)
        }
    }

    override suspend fun unload() {
        withContext(Dispatchers.IO) {
            listOf(visionSession, embedSession, encoderSession, decoderSession).forEach {
                runCatching { it?.close() }
            }
            visionSession = null
            embedSession = null
            encoderSession = null
            decoderSession = null
            tokenizer = null
            generator = null
            imageProcessor = null
            cachedVisionFeatures = null
        }
    }

    /** One-sentence-plus scene description (<DETAILED_CAPTION> task). */
    suspend fun describe(bitmap: Bitmap): String = withContext(Dispatchers.Default) {
        val start = System.nanoTime()
        val features = encodeImage(bitmap)
        val encoded = System.nanoTime()
        cachedVisionFeatures = features
        val text = tidy(runTask(features, CAPTION_PROMPT, maxNewTokens = 55))
        lastTimings = Timings(
            visionEncodeMs = (encoded - start) / 1_000_000,
            generateMs = (System.nanoTime() - encoded) / 1_000_000,
        )
        text
    }

    /**
     * "Tell me more" follow-up (<MORE_DETAILED_CAPTION> task). Reuses the cached
     * vision features from the last describe() when available.
     */
    suspend fun describeMore(bitmap: Bitmap?): String = withContext(Dispatchers.Default) {
        val start = System.nanoTime()
        val features = cachedVisionFeatures
            ?: bitmap?.let { encodeImage(it).also { f -> cachedVisionFeatures = f } }
            ?: error("No image available for a follow-up description")
        val encoded = System.nanoTime()
        val text = tidy(runTask(features, MORE_DETAILED_PROMPT, maxNewTokens = 90))
        lastTimings = Timings(
            visionEncodeMs = (encoded - start) / 1_000_000,
            generateMs = (System.nanoTime() - encoded) / 1_000_000,
        )
        text
    }

    private fun createSession(file: File): OrtSession =
        OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(NUM_THREADS)
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            env.createSession(file.absolutePath, opts)
        }

    private fun encodeImage(bitmap: Bitmap): FloatArray {
        val vision = visionSession ?: error("Describe engine not loaded")
        imageProcessor!!.toPixelValues(bitmap).use { pixels ->
            vision.run(mapOf("pixel_values" to pixels)).use { result ->
                val tensor = result.get(0) as OnnxTensor
                val buffer = tensor.floatBuffer
                val features = FloatArray(buffer.remaining())
                buffer.get(features)
                return features
            }
        }
    }

    private fun runTask(features: FloatArray, prompt: String, maxNewTokens: Int): String {
        val embed = embedSession ?: error("Describe engine not loaded")
        val encoder = encoderSession!!
        val gen = generator!!
        val promptIds = tokenizer!!.encode(prompt)

        val idsBuffer = ByteBuffer.allocateDirect(promptIds.size * 8)
            .order(ByteOrder.nativeOrder()).asLongBuffer()
        idsBuffer.put(promptIds).rewind()
        OnnxTensor.createTensor(env, idsBuffer, longArrayOf(1, promptIds.size.toLong())).use { ids ->
            embed.run(mapOf("input_ids" to ids)).use { embedResult ->
                val textEmbeds = embedResult.get(0) as OnnxTensor
                val textShape = textEmbeds.info.shape // [1, T, hidden]
                val hidden = textShape[2].toInt()
                val visionSeq = features.size / hidden
                val total = visionSeq + textShape[1].toInt()

                // inputs_embeds = concat(image_features, text_embeds) along seq.
                val combined = ByteBuffer.allocateDirect(total * hidden * 4)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer()
                combined.put(features)
                combined.put(textEmbeds.floatBuffer)
                combined.rewind()

                val maskBuffer = ByteBuffer.allocateDirect(total * 8)
                    .order(ByteOrder.nativeOrder()).asLongBuffer()
                repeat(total) { maskBuffer.put(1L) }
                maskBuffer.rewind()

                OnnxTensor.createTensor(
                    env, combined, longArrayOf(1, total.toLong(), hidden.toLong())
                ).use { inputsEmbeds ->
                    OnnxTensor.createTensor(env, maskBuffer, longArrayOf(1, total.toLong()))
                        .use { attentionMask ->
                            encoder.run(
                                mapOf(
                                    "inputs_embeds" to inputsEmbeds,
                                    "attention_mask" to attentionMask,
                                )
                            ).use { encoderResult ->
                                val hiddenStates = encoderResult.get(0) as OnnxTensor
                                return gen.generate(hiddenStates, attentionMask, maxNewTokens)
                            }
                        }
                }
            }
        }
    }

    // Never hand the TTS a caption cut off mid-sentence by the token budget,
    // and drop the photo-centric boilerplate — the listener isn't looking at
    // "an image", they're standing in the scene.
    private fun tidy(raw: String): String {
        var text = raw.trim()
        if (text.isEmpty()) return "I couldn't come up with a description. Please try again."
        var stripped = true
        while (stripped) {
            stripped = false
            for (prefix in BOILERPLATE_PREFIXES) {
                if (text.startsWith(prefix, ignoreCase = true)) {
                    text = text.removeRange(0, prefix.length).trimStart(' ', ',')
                    stripped = true
                }
            }
        }
        text = text.replaceFirstChar { it.uppercase() }
        val lastStop = maxOf(text.lastIndexOf('.'), text.lastIndexOf('!'), text.lastIndexOf('?'))
        return if (lastStop >= MIN_KEEP_CHARS) text.substring(0, lastStop + 1) else text
    }

    companion object {
        private const val NUM_THREADS = 4
        private const val MIN_KEEP_CHARS = 20

        // Florence-2 maps task tokens to fixed natural-language prompts
        // (preprocessor_config.json task_prompts_without_inputs).
        private const val CAPTION_PROMPT =
            "Describe in detail what is shown in the image."                         // <DETAILED_CAPTION>
        private const val MORE_DETAILED_PROMPT =
            "Describe with a paragraph what is shown in the image."                  // <MORE_DETAILED_CAPTION>

        private val BOILERPLATE_PREFIXES = listOf(
            "The image shows",
            "The image is of",
            "The image features",
            "The image depicts",
            "This image shows",
            "In this image",
            "The photo shows",
            "A picture of",
            "An image of",
        )
    }
}
