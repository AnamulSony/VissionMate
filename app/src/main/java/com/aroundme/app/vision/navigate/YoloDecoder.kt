package com.aroundme.app.vision.navigate

/** How a source frame was fitted into the square model input. */
data class Letterbox(
    val scale: Float,
    val padX: Float,
    val padY: Float,
    val srcWidth: Int,
    val srcHeight: Int,
)

/**
 * Pure decode of Ultralytics YOLO11 TFLite output. No LiteRT or Android types
 * so the box math and NMS are unit-testable on the JVM.
 *
 * The exported graph does NOT embed NMS. Output is [1, 4+nc, anchors]
 * (channels-first) with xywh box centers; TFLite exports normalize coords to
 * 0..1 while ONNX exports keep input pixels, so the scale is auto-detected.
 */
object YoloDecoder {

    /** Box in model-input pixels (or source pixels after [deLetterbox]). */
    data class Detection(
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float,
        val classIndex: Int,
        val score: Float,
    )

    /**
     * @param output flat tensor values
     * @param channels 4 + numClasses (the small dimension)
     * @param anchors prediction count, e.g. 8400 (the large dimension)
     * @param channelsFirst true for shape [1, channels, anchors]
     */
    fun decode(
        output: FloatArray,
        channels: Int,
        anchors: Int,
        inputSize: Int,
        channelsFirst: Boolean = true,
        confThreshold: Float = 0.25f,
    ): List<Detection> {
        val numClasses = channels - 4
        require(numClasses > 0) { "channels=$channels leaves no class scores" }

        fun at(c: Int, a: Int): Float =
            if (channelsFirst) output[c * anchors + a] else output[a * channels + c]

        // TFLite exports emit normalized 0..1 boxes; ONNX emits input pixels.
        var maxBox = 0f
        for (a in 0 until anchors) {
            for (c in 0 until 4) {
                val v = at(c, a)
                if (v > maxBox) maxBox = v
            }
        }
        val boxScale = if (maxBox <= 2f) inputSize.toFloat() else 1f

        val result = ArrayList<Detection>()
        for (a in 0 until anchors) {
            var bestClass = -1
            var bestScore = confThreshold
            for (c in 0 until numClasses) {
                val s = at(4 + c, a)
                if (s > bestScore) {
                    bestScore = s
                    bestClass = c
                }
            }
            if (bestClass < 0) continue
            val cx = at(0, a) * boxScale
            val cy = at(1, a) * boxScale
            val w = at(2, a) * boxScale
            val h = at(3, a) * boxScale
            result.add(
                Detection(
                    x1 = cx - w / 2f, y1 = cy - h / 2f,
                    x2 = cx + w / 2f, y2 = cy + h / 2f,
                    classIndex = bestClass, score = bestScore,
                )
            )
        }
        return result
    }

    /** Greedy class-wise NMS. */
    fun nms(
        detections: List<Detection>,
        iouThreshold: Float = 0.45f,
        maxResults: Int = 20,
    ): List<Detection> {
        val sorted = detections.sortedByDescending { it.score }
        val kept = ArrayList<Detection>()
        for (candidate in sorted) {
            if (kept.size >= maxResults) break
            val overlaps = kept.any {
                it.classIndex == candidate.classIndex && iou(it, candidate) > iouThreshold
            }
            if (!overlaps) kept.add(candidate)
        }
        return kept
    }

    /** Map boxes from model-input coordinates back to source-image pixels. */
    fun deLetterbox(detections: List<Detection>, lb: Letterbox): List<Detection> =
        detections.map {
            Detection(
                x1 = ((it.x1 - lb.padX) / lb.scale).coerceIn(0f, lb.srcWidth.toFloat()),
                y1 = ((it.y1 - lb.padY) / lb.scale).coerceIn(0f, lb.srcHeight.toFloat()),
                x2 = ((it.x2 - lb.padX) / lb.scale).coerceIn(0f, lb.srcWidth.toFloat()),
                y2 = ((it.y2 - lb.padY) / lb.scale).coerceIn(0f, lb.srcHeight.toFloat()),
                classIndex = it.classIndex,
                score = it.score,
            )
        }

    fun iou(a: Detection, b: Detection): Float {
        val ix = maxOf(0f, minOf(a.x2, b.x2) - maxOf(a.x1, b.x1))
        val iy = maxOf(0f, minOf(a.y2, b.y2) - maxOf(a.y1, b.y1))
        val inter = ix * iy
        if (inter <= 0f) return 0f
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        return inter / (areaA + areaB - inter)
    }
}
