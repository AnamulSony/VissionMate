package com.aroundme.app.vision.describe

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Minimal byte-level BPE tokenizer for Florence-2's BART vocabulary, loaded
 * from the model repo's tokenizer.json. Implements exactly what caption
 * generation needs: GPT-2-style pre-tokenization, BPE merges, the BART
 * post-processor (<s> ... </s>), and special-token-skipping decode. Kept
 * in-repo (~200 lines) instead of pulling in a tokenizer dependency.
 */
class FlorenceTokenizer private constructor(
    private val vocab: Map<String, Int>,
    private val mergeRanks: Map<Long, Int>,
    private val specialIds: Set<Int>,
    private val idToToken: Map<Int, String>,
) {

    private val byteToChar: CharArray = buildByteToChar()
    private val charToByte: Map<Char, Int> =
        byteToChar.withIndex().associate { (b, c) -> c to b }
    private val bpeCache = HashMap<String, List<String>>()

    /** Encode with BART post-processing: <s> tokens </s>. */
    fun encode(text: String): LongArray {
        val ids = ArrayList<Long>()
        ids.add(BOS.toLong())
        for (match in PRETOKENIZE.findAll(text)) {
            val mapped = buildString {
                for (b in match.value.toByteArray(Charsets.UTF_8)) {
                    append(byteToChar[b.toInt() and 0xFF])
                }
            }
            for (piece in bpe(mapped)) {
                ids.add((vocab[piece] ?: UNK).toLong())
            }
        }
        ids.add(EOS.toLong())
        return ids.toLongArray()
    }

    /** Decode, skipping all special/added tokens (task tokens, <s>, </s>, ...). */
    fun decode(ids: List<Long>): String {
        val bytes = ArrayList<Byte>(ids.size * 4)
        for (idLong in ids) {
            val id = idLong.toInt()
            if (id in specialIds) continue
            val token = idToToken[id] ?: continue
            for (c in token) {
                charToByte[c]?.let { bytes.add(it.toByte()) }
            }
        }
        return String(bytes.toByteArray(), Charsets.UTF_8).trim()
    }

    private fun bpe(token: String): List<String> {
        bpeCache[token]?.let { return it }
        var word: MutableList<String> = token.map { it.toString() }.toMutableList()
        while (word.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestIndex = -1
            for (i in 0 until word.size - 1) {
                val rank = mergeRanks[pairKey(word[i], word[i + 1])] ?: continue
                if (rank < bestRank) {
                    bestRank = rank
                    bestIndex = i
                }
            }
            if (bestIndex < 0) break
            val mergedPair = word[bestIndex] + word[bestIndex + 1]
            val next = ArrayList<String>(word.size - 1)
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 &&
                    word[i] + word[i + 1] == mergedPair &&
                    mergeRanks[pairKey(word[i], word[i + 1])] == bestRank
                ) {
                    next.add(mergedPair)
                    i += 2
                } else {
                    next.add(word[i])
                    i += 1
                }
            }
            word = next
        }
        bpeCache[token] = word
        return word
    }

    private fun pairKey(a: String, b: String): Long {
        // Merge parts are themselves vocab entries; encode the pair compactly.
        val ai = vocab[a] ?: return -1
        val bi = vocab[b] ?: return -1
        return ai.toLong() shl 20 or bi.toLong()
    }

    companion object {
        const val BOS = 0
        const val PAD = 1
        const val EOS = 2
        const val UNK = 3

        // GPT-2/BART pre-tokenizer pattern.
        private val PRETOKENIZE = Regex(
            """'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        )

        fun load(tokenizerJson: File): FlorenceTokenizer = fromJson(tokenizerJson.readText())

        fun fromJson(json: String): FlorenceTokenizer {
            val root = JSONObject(json)
            val model = root.getJSONObject("model")

            val vocabJson = model.getJSONObject("vocab")
            val vocab = HashMap<String, Int>(vocabJson.length() * 2)
            for (key in vocabJson.keys()) vocab[key] = vocabJson.getInt(key)

            val idToToken = HashMap<Int, String>(vocab.size * 2)
            vocab.forEach { (t, i) -> idToToken[i] = t }

            val specialIds = HashSet<Int>()
            specialIds.addAll(listOf(BOS, PAD, EOS, UNK))
            val added: JSONArray? = root.optJSONArray("added_tokens")
            if (added != null) {
                for (i in 0 until added.length()) {
                    val entry = added.getJSONObject(i)
                    val id = entry.getInt("id")
                    specialIds.add(id)
                    idToToken[id] = entry.getString("content")
                }
            }

            val mergesArray = model.getJSONArray("merges")
            val mergeRanks = HashMap<Long, Int>(mergesArray.length() * 2)
            for (i in 0 until mergesArray.length()) {
                val (a, b) = when (val entry = mergesArray.get(i)) {
                    is String -> {
                        val space = entry.indexOf(' ')
                        entry.substring(0, space) to entry.substring(space + 1)
                    }
                    is JSONArray -> entry.getString(0) to entry.getString(1)
                    else -> continue
                }
                val ai = vocab[a] ?: continue
                val bi = vocab[b] ?: continue
                mergeRanks[ai.toLong() shl 20 or bi.toLong()] = i
            }

            return FlorenceTokenizer(vocab, mergeRanks, specialIds, idToToken)
        }

        // GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to
        // 256+n, giving a reversible byte<->char mapping with no whitespace chars.
        private fun buildByteToChar(): CharArray {
            val printable = (33..126) + (161..172) + (174..255)
            val table = CharArray(256)
            var n = 0
            for (b in 0..255) {
                table[b] = if (b in printable) b.toChar() else (256 + n++).toChar()
            }
            return table
        }
    }
}
