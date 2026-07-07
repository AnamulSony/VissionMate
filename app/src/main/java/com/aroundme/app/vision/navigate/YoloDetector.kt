package com.aroundme.app.vision.navigate

import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * YOLO11n via LiteRT. Delegate policy per the plan: GPU delegate + fp32 model
 * when the CompatibilityList approves this device (fp32 because the GPU
 * delegate runs it in fp16 internally, while the onnx2tf fp16 export fails to
 * prepare), otherwise CPU/XNNPACK 4 threads + int8 model. GPU is an
 * optimization — any GPU failure falls back to CPU at load or first inference.
 *
 * Not thread-safe; the nav loop thread owns it end to end.
 */
class YoloDetector(private val context: Context) {

    enum class Backend { GPU_FP32, CPU_INT8 }

    data class LabeledDetection(
        val label: String,
        val severity: Severity,
        val box: YoloDecoder.Detection, // source-image pixels
    )

    var backend: Backend = Backend.CPU_INT8
        private set
    val inputSize: Int get() = inputDim

    // Class list ships next to the weights so a hazard-finetuned model (new
    // taxonomy) swaps in by replacing assets only. Falls back to COCO.
    private var labels: Array<String> = COCO_LABELS

    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    private var inputDim = 640
    private var outChannels = 0
    private var outAnchors = 0
    private var channelsFirst = true
    private var outputBytes: ByteBuffer? = null
    private var outputFloats = FloatArray(0)

    fun load(preferGpu: Boolean = true) {
        if (interpreter != null) return
        labels = loadLabels() ?: COCO_LABELS
        val gpuOk = preferGpu && runCatching {
            CompatibilityList().use { it.isDelegateSupportedOnThisDevice }
        }.getOrDefault(false)
        if (gpuOk) {
            try {
                createInterpreter(Backend.GPU_FP32)
                return
            } catch (e: Exception) {
                Log.w(TAG, "GPU delegate load failed, falling back to CPU", e)
                closeInterpreter()
            }
        }
        createInterpreter(Backend.CPU_INT8)
    }

    /** Thermal fallback: drop the GPU delegate, keep navigating on CPU. */
    fun switchToCpu() {
        if (backend == Backend.CPU_INT8) return
        closeInterpreter()
        createInterpreter(Backend.CPU_INT8)
    }

    fun detect(input: ByteBuffer, letterbox: Letterbox): List<LabeledDetection> {
        val interp = interpreter ?: error("YoloDetector not loaded")
        val out = outputBytes ?: error("YoloDetector not loaded")
        input.rewind()
        out.rewind()
        try {
            interp.run(input, out)
        } catch (e: Exception) {
            if (backend == Backend.GPU_FP32) {
                Log.w(TAG, "GPU inference failed, switching to CPU", e)
                switchToCpu()
                return detect(input, letterbox)
            }
            throw e
        }
        out.rewind()
        out.asFloatBuffer().get(outputFloats)

        val raw = YoloDecoder.decode(
            outputFloats, outChannels, outAnchors, inputDim, channelsFirst, CONF_THRESHOLD
        )
        val kept = YoloDecoder.deLetterbox(YoloDecoder.nms(raw, IOU_THRESHOLD), letterbox)
        val minArea = MIN_BOX_FRACTION * letterbox.srcWidth * letterbox.srcHeight
        return kept.mapNotNull { det ->
            val label = labels.getOrNull(det.classIndex) ?: return@mapNotNull null
            if ((det.x2 - det.x1) * (det.y2 - det.y1) < minArea) return@mapNotNull null
            LabeledDetection(label, severityOf(label), det)
        }
    }

    fun close() = closeInterpreter()

    private fun createInterpreter(target: Backend) {
        val options = Interpreter.Options()
        if (target == Backend.GPU_FP32) {
            val delegate = GpuDelegate(CompatibilityList().use { it.bestOptionsForThisDevice })
            gpuDelegate = delegate
            options.addDelegate(delegate)
        } else {
            options.setNumThreads(CPU_THREADS)
        }
        val asset = if (target == Backend.GPU_FP32) ASSET_FP32 else ASSET_INT8
        interpreter = Interpreter(mapAsset(asset), options)
        backend = target
        readShapes()
        Log.i(TAG, "Loaded $asset on $backend, output [$outChannels x $outAnchors]")
    }

    private fun readShapes() {
        val interp = interpreter!!
        val inShape = interp.getInputTensor(0).shape() // [1, h, w, 3]
        inputDim = inShape[1]
        val outShape = interp.getOutputTensor(0).shape() // [1, 84, 8400] or [1, 8400, 84]
        channelsFirst = outShape[1] < outShape[2]
        outChannels = minOf(outShape[1], outShape[2])
        outAnchors = maxOf(outShape[1], outShape[2])
        val outCount = outShape.fold(1) { acc, d -> acc * d }
        outputBytes = ByteBuffer.allocateDirect(outCount * 4).order(ByteOrder.nativeOrder())
        outputFloats = FloatArray(outCount)
        check(interp.getInputTensor(0).dataType() == org.tensorflow.lite.DataType.FLOAT32) {
            "Expected float32 model input (Ultralytics TFLite exports keep float I/O)"
        }
    }

    private fun closeInterpreter() {
        runCatching { interpreter?.close() }
        runCatching { gpuDelegate?.close() }
        interpreter = null
        gpuDelegate = null
    }

    // One label per line, index = class id, underscores become spaces
    // ("stairs_down" → spoken "stairs down").
    private fun loadLabels(): Array<String>? = runCatching {
        context.assets.open(ASSET_LABELS).bufferedReader().readLines()
            .map { it.trim().replace('_', ' ') }
            .filter { it.isNotEmpty() }
            .toTypedArray()
            .takeIf { it.isNotEmpty() }
    }.getOrNull()

    private fun mapAsset(path: String): MappedByteBuffer =
        context.assets.openFd(path).use { fd ->
            FileInputStream(fd.fileDescriptor).channel.use { channel ->
                channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }

    companion object {
        private const val TAG = "YoloDetector"
        // YOLO11s: ~2× the COCO accuracy of the nano model. The Adreno GPU runs
        // fp32 in ~real time; CPU gets the int8 quant for thermal headroom.
        private const val ASSET_FP32 = "models/yolo11s_fp32.tflite"
        private const val ASSET_INT8 = "models/yolo11s_int8.tflite"
        private const val ASSET_LABELS = "models/labels.txt"
        private const val CPU_THREADS = 4
        // 0.35 (up from the usual 0.25): a false "person ahead" costs a blind
        // user trust and detours; missing a far object just delays the callout
        // until the next frame batch.
        private const val CONF_THRESHOLD = 0.35f
        private const val IOU_THRESHOLD = 0.45f
        // Ignore boxes under 1% of the frame: far/noisy, not a mobility hazard yet.
        private const val MIN_BOX_FRACTION = 0.01f

        /**
         * Severity by label. Includes the future hazard-finetune taxonomy
         * (stairs/curb/hole/...) so swapping in fine-tuned weights later only
         * changes the label list, not this code.
         */
        fun severityOf(label: String): Severity = when (label) {
            "stairs up", "stairs down", "curb", "hole", "tactile paving" -> Severity.DANGER
            "person", "bicycle", "vehicle", "car", "motorcycle", "bus", "truck", "train",
            "dog", "horse", "pole", "pole or bollard", "barrier" -> Severity.WARNING
            else -> Severity.INFO
        }

        val COCO_LABELS = arrayOf(
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
            "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush",
        )
    }
}
