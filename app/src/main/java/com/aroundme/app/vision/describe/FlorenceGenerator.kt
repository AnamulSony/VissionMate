package com.aroundme.app.vision.describe

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxTensorLike
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Greedy KV-cache decoding against Florence-2's merged decoder graph
 * (decoder_model_merged: prefill via use_cache_branch=false, then cached steps).
 *
 * Result-lifetime rules (ORT Results own their tensors and closing a Result
 * invalidates them): the prefill Result stays open for the whole generation
 * because some merged exports return zero-length cross-attention KV in the
 * cache branch, in which case the prefill's cross KV is reused every step.
 * Otherwise only the previous and current step Results are kept open.
 */
class FlorenceGenerator(
    private val env: OrtEnvironment,
    private val embedTokens: OrtSession,
    private val decoder: OrtSession,
    private val tokenizer: FlorenceTokenizer,
) {

    private val pastInputNames: List<String> =
        decoder.inputNames.filter { it.startsWith("past_key_values.") }.sorted()
    private val embedOutputName: String = embedTokens.outputNames.first()
    private val kvHeads: Long
    private val kvHeadDim: Long

    init {
        require(pastInputNames.isNotEmpty()) {
            "decoder_model_merged has no past_key_values inputs — wrong model file?"
        }
        val shape = (decoder.inputInfo.getValue(pastInputNames.first()).info as TensorInfo).shape
        kvHeads = shape.getOrNull(1)?.takeIf { it > 0 } ?: 12L
        kvHeadDim = shape.getOrNull(3)?.takeIf { it > 0 } ?: 64L
    }

    fun generate(
        encoderHiddenStates: OnnxTensor,
        encoderAttentionMask: OnnxTensor,
        maxNewTokens: Int,
    ): String {
        val generated = ArrayList<Long>()
        val past = HashMap<String, OnnxTensor>()
        val empties = ArrayList<OnnxTensor>()
        var prefill: OrtSession.Result? = null
        var previous: OrtSession.Result? = null
        var current: OrtSession.Result? = null
        try {
            for (name in pastInputNames) {
                val empty = OnnxTensor.createTensor(
                    env,
                    ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder()).asFloatBuffer(),
                    longArrayOf(1, kvHeads, 0, kvHeadDim)
                )
                past[name] = empty
                empties.add(empty)
            }

            var inputToken = DECODER_START
            var step = 0
            while (step < maxNewTokens) {
                val embedResult = runEmbed(inputToken)
                val useCache = boolTensor(step > 0)
                val result = try {
                    val feeds = HashMap<String, OnnxTensorLike>(past.size + 4)
                    feeds["inputs_embeds"] = embedResult.get(embedOutputName).get() as OnnxTensor
                    feeds["encoder_hidden_states"] = encoderHiddenStates
                    feeds["encoder_attention_mask"] = encoderAttentionMask
                    feeds["use_cache_branch"] = useCache
                    feeds.putAll(past)
                    decoder.run(feeds)
                } finally {
                    embedResult.close()
                    useCache.close()
                }

                for (name in pastInputNames) {
                    val presentName = name.replaceFirst("past_key_values", "present")
                    val value = result.get(presentName)
                    if (value.isPresent) {
                        val tensor = value.get() as OnnxTensor
                        // The cache branch emits dummy cross-attention KV with a
                        // zero somewhere in the shape (batch or seq depending on
                        // the export). Feeding one back breaks the decoder
                        // ("cannot broadcast on dim 0"), so a present tensor
                        // replaces the cache only when every dim is real.
                        if (tensor.info.shape.all { it > 0L }) past[name] = tensor
                    }
                }

                if (previous != null && previous !== prefill) previous.close()
                previous = current
                current = result
                if (step == 0) prefill = result

                // BART generation: position 0 is the decoder-start token whose
                // logits are discarded in favour of the forced BOS token.
                val nextToken = if (step == 0) FORCED_BOS else pickNext(result, generated)
                step++
                if (nextToken == EOS) break
                generated.add(nextToken)
                inputToken = nextToken
            }
            return tokenizer.decode(generated)
        } finally {
            empties.forEach { runCatching { it.close() } }
            listOfNotNull(previous, current, prefill).distinct()
                .forEach { runCatching { it.close() } }
        }
    }

    private fun runEmbed(token: Long): OrtSession.Result {
        val buf = ByteBuffer.allocateDirect(8).order(ByteOrder.nativeOrder()).asLongBuffer()
        buf.put(token).rewind()
        return OnnxTensor.createTensor(env, buf, longArrayOf(1, 1)).use { ids ->
            embedTokens.run(mapOf("input_ids" to ids))
        }
    }

    private fun boolTensor(value: Boolean): OnnxTensor {
        val buf = ByteBuffer.allocateDirect(1)
        buf.put(if (value) 1 else 0).rewind()
        return OnnxTensor.createTensor(env, buf, longArrayOf(1), OnnxJavaType.BOOL)
    }

    private fun pickNext(result: OrtSession.Result, generated: List<Long>): Long {
        val logits = result.get("logits").get() as OnnxTensor
        val shape = logits.info.shape // [1, seq, vocab]
        val vocab = shape[2].toInt()
        val buffer = logits.floatBuffer
        val offset = (shape[1].toInt() - 1) * vocab
        val banned = bannedNgramCompletions(generated)
        var best = 0
        var bestScore = Float.NEGATIVE_INFINITY
        for (v in 0 until vocab) {
            if (banned.isNotEmpty() && v.toLong() in banned) continue
            val score = buffer.get(offset + v)
            if (score > bestScore) {
                bestScore = score
                best = v
            }
        }
        return best.toLong()
    }

    // no_repeat_ngram_size=3 (from the model's generation_config): ban any token
    // that would complete an already-seen trigram. Cheap and prevents the
    // caption loops greedy decoding is prone to.
    private fun bannedNgramCompletions(generated: List<Long>): Set<Long> {
        val n = NO_REPEAT_NGRAM
        if (generated.size < n - 1) return emptySet()
        val prefix = generated.subList(generated.size - (n - 1), generated.size)
        val banned = HashSet<Long>()
        for (i in 0..generated.size - n) {
            if (generated.subList(i, i + n - 1) == prefix) banned.add(generated[i + n - 1])
        }
        return banned
    }

    companion object {
        // From the model's generation_config.json.
        const val DECODER_START = 2L
        const val FORCED_BOS = 0L
        const val EOS = 2L
        private const val NO_REPEAT_NGRAM = 3
    }
}
