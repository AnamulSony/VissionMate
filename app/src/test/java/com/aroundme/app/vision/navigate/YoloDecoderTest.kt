package com.aroundme.app.vision.navigate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class YoloDecoderTest {

    // 2 classes, 4 anchors, channels-first [1, 6, 4] flattened.
    // anchor0: person-ish box (100,200,40,80) class0=0.9
    // anchor1: overlaps anchor0, same class, lower score 0.8 → NMS-suppressed
    // anchor2: distinct box (400,300,60,60) class1=0.7
    // anchor3: below confidence threshold
    private fun syntheticOutput(scale: Float = 1f): FloatArray {
        val channels = 6
        val anchors = 4
        val out = FloatArray(channels * anchors)
        fun set(c: Int, a: Int, v: Float) { out[c * anchors + a] = v }
        // cx, cy, w, h
        set(0, 0, 100f * scale); set(1, 0, 200f * scale); set(2, 0, 40f * scale); set(3, 0, 80f * scale)
        set(0, 1, 105f * scale); set(1, 1, 205f * scale); set(2, 1, 40f * scale); set(3, 1, 80f * scale)
        set(0, 2, 400f * scale); set(1, 2, 300f * scale); set(2, 2, 60f * scale); set(3, 2, 60f * scale)
        set(0, 3, 50f * scale); set(1, 3, 50f * scale); set(2, 3, 10f * scale); set(3, 3, 10f * scale)
        // class scores
        set(4, 0, 0.9f); set(5, 0, 0.1f)
        set(4, 1, 0.8f); set(5, 1, 0.05f)
        set(4, 2, 0.1f); set(5, 2, 0.7f)
        set(4, 3, 0.2f); set(5, 3, 0.1f)
        return out
    }

    @Test
    fun `decode keeps only detections above the confidence threshold`() {
        val dets = YoloDecoder.decode(
            syntheticOutput(), channels = 6, anchors = 4, inputSize = 640, confThreshold = 0.25f
        )
        assertEquals(3, dets.size)
        val first = dets.first { it.classIndex == 0 && it.score > 0.85f }
        assertEquals(80f, first.x1, 1e-3f)
        assertEquals(160f, first.y1, 1e-3f)
        assertEquals(120f, first.x2, 1e-3f)
        assertEquals(240f, first.y2, 1e-3f)
    }

    @Test
    fun `normalized tflite output is auto-scaled to input pixels`() {
        val pixel = YoloDecoder.decode(
            syntheticOutput(), channels = 6, anchors = 4, inputSize = 640
        )
        val normalized = YoloDecoder.decode(
            syntheticOutput(scale = 1f / 640f), channels = 6, anchors = 4, inputSize = 640
        )
        assertEquals(pixel.size, normalized.size)
        pixel.zip(normalized).forEach { (p, n) ->
            assertEquals(p.x1, n.x1, 0.1f)
            assertEquals(p.y2, n.y2, 0.1f)
            assertEquals(p.classIndex, n.classIndex)
        }
    }

    @Test
    fun `nms suppresses same-class overlaps but keeps other classes`() {
        val dets = YoloDecoder.decode(
            syntheticOutput(), channels = 6, anchors = 4, inputSize = 640
        )
        val kept = YoloDecoder.nms(dets, iouThreshold = 0.45f)
        assertEquals(2, kept.size)
        assertEquals(0.9f, kept.first { it.classIndex == 0 }.score, 1e-4f)
        assertEquals(0.7f, kept.first { it.classIndex == 1 }.score, 1e-4f)
    }

    @Test
    fun `nms keeps overlapping boxes of different classes`() {
        val a = YoloDecoder.Detection(0f, 0f, 100f, 100f, classIndex = 0, score = 0.9f)
        val b = YoloDecoder.Detection(5f, 5f, 105f, 105f, classIndex = 1, score = 0.8f)
        assertEquals(2, YoloDecoder.nms(listOf(a, b)).size)
    }

    @Test
    fun `deLetterbox maps back to source pixels and clamps`() {
        // 1280x960 source → scale 0.5 into 640x640 with padY 80.
        val lb = Letterbox(scale = 0.5f, padX = 0f, padY = 80f, srcWidth = 1280, srcHeight = 960)
        val det = YoloDecoder.Detection(100f, 180f, 200f, 600f, 0, 0.9f)
        val mapped = YoloDecoder.deLetterbox(listOf(det), lb).single()
        assertEquals(200f, mapped.x1, 1e-3f)
        assertEquals(200f, mapped.y1, 1e-3f)
        assertEquals(400f, mapped.x2, 1e-3f)
        assertEquals(960f, mapped.y2, 1e-3f) // 1040 clamped to source height
    }

    @Test
    fun `iou is symmetric and bounded`() {
        val a = YoloDecoder.Detection(0f, 0f, 100f, 100f, 0, 1f)
        val b = YoloDecoder.Detection(50f, 50f, 150f, 150f, 0, 1f)
        val iou = YoloDecoder.iou(a, b)
        assertEquals(iou, YoloDecoder.iou(b, a), 1e-6f)
        assertTrue(iou in 0f..1f)
        assertEquals(2500f / 17500f, iou, 1e-4f)
        assertEquals(0f, YoloDecoder.iou(a, YoloDecoder.Detection(200f, 200f, 300f, 300f, 0, 1f)), 0f)
    }
}
