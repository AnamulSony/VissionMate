package com.aroundme.app.vision.describe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * BPE mechanics against a miniature vocabulary: merge order, the GPT-2
 * byte↔char space mapping (Ġ = U+0120), BART <s>…</s> post-processing, and
 * special-token skipping on decode.
 */
class FlorenceTokenizerTest {

    // "hello" merges h+e, l+l, he+ll, hell+o; " world" merges through Ġworld.
    private val json = """
        {
          "added_tokens": [{"id": 50264, "content": "<CAPTION>"}],
          "model": {
            "vocab": {
              "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
              "h": 4, "e": 5, "l": 6, "o": 7, "w": 8, "r": 9, "d": 10,
              "Ġ": 11,
              "he": 12, "ll": 13, "hello": 14,
              "Ġw": 15, "or": 16, "ld": 17, "Ġworld": 18,
              "hell": 19, "Ġwor": 20
            },
            "merges": [
              "h e", "l l", "he ll", "hell o",
              "Ġ w", "o r", "l d", "Ġw or", "Ġwor ld"
            ]
          }
        }
    """.trimIndent()

    private val tokenizer = FlorenceTokenizer.fromJson(json)

    @Test
    fun `encode applies merges in rank order and wraps with bos eos`() {
        assertArrayEquals(longArrayOf(0, 14, 18, 2), tokenizer.encode("hello world"))
    }

    @Test
    fun `decode round trips and restores the space byte`() {
        val ids = tokenizer.encode("hello world").toList()
        assertEquals("hello world", tokenizer.decode(ids))
    }

    @Test
    fun `decode skips special and added tokens`() {
        assertEquals("hello world", tokenizer.decode(listOf(0L, 14L, 50264L, 18L, 2L, 1L)))
    }

    @Test
    fun `unknown pieces map to unk and vanish on decode`() {
        val ids = tokenizer.encode("zz")
        assertEquals(0L, ids.first())
        assertEquals(2L, ids.last())
        assertEquals("", tokenizer.decode(ids.toList()))
    }

    @Test
    fun `partial merges stop when no pair has a rank`() {
        // "held": h+e (rank 0) and l+d (rank 6) merge; (he,ld) has no rank → he,ld
        assertArrayEquals(longArrayOf(0, 12, 17, 2), tokenizer.encode("held"))
    }
}
