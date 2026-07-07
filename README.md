# VisionMate — On-Device Assistive Vision for Blind / Low-Vision Users

A POC Android app that lets blind users understand their surroundings using the device
camera and **fully on-device** ML — no cloud API key, no server, no per-request cost,
works in airplane mode. One accessible full-screen surface, three gestures:

| Gesture                        | Feature            | Engine (all on-device)                                     |
|--------------------------------|--------------------|------------------------------------------------------------|
| Tap                            | Describe the scene | Florence-2-base-ft, int8 ONNX, ONNX Runtime Mobile (CPU)   |
| Double-tap                     | Read text aloud    | ML Kit Text Recognition (bundled, offline)                 |
| Press & hold (tap again stops) | Navigate           | YOLO11s (LiteRT, GPU/CPU) + ARCore Depth API + audio cues  |

With TalkBack running (its touch exploration consumes screen gestures), the volume keys
take over: **volume-up = describe / stop navigation, volume-down = read text,
long-press volume-up = start navigation**. The screen stays awake while the app is open.

Target device: Samsung Galaxy S22+ (8 GB RAM, no ToF — depth comes from motion).
The Describe and Navigate model stacks are **mutually exclusive in memory**
(`vision/ModelArbiter.kt`) to avoid OOM kills.

---

## Setup

### 1. Configure `local.properties`

```
cp local.properties.template local.properties
```

```properties
sdk.dir=C\:\\Users\\YourName\\AppData\\Local\\Android\\Sdk
```

### 2. Build & Run

1. Open the project in **Android Studio** (Ladybug or newer recommended).
2. Let Gradle sync.
3. Connect a physical Android device (API 26+; ARCore-capable for Navigate) via USB.
4. Press **Run**.

> Speech recognition and ARCore both need a physical device — the emulator won't cut it.

### 3. First run

- **Read Aloud** and **Navigate** work immediately (YOLO weights ship in `assets/models/`).
- The first **tap (Describe)** downloads the Florence-2 int8 weights (~275 MB, Hugging
  Face) into app storage with spoken progress. One-time; fully offline afterwards.
- Grant **Camera** and **Microphone** when asked; the app speaks recovery instructions if denied.

---

## Architecture

```
app/src/main/java/com/aroundme/app/
├── MainActivity.kt                  # Single activity, gestures, Compose UI
├── AroundMeViewModel.kt             # State machine; routes gestures → engines via arbiter
├── vision/
│   ├── VisionEngine.kt              # load()/unload() contract for every model stack
│   ├── ModelArbiter.kt              # Memory gatekeeper: DESCRIBE ⊕ NAVIGATE, never both
│   ├── ModelRepository.kt           # First-run downloader (resume + SHA-256 pinned)
│   ├── ocr/MlKitOcrEngine.kt        # Read Aloud
│   ├── describe/                    # Florence-2: image proc, BPE tokenizer, KV-cache decode
│   └── navigate/                    # Headless ARCore + YOLO + depth + announcement policy
│       ├── NavigateEngine.kt        # Owns the 5 Hz sense→detect→range→announce loop
│       ├── ArCoreSessionManager.kt  # Session/camera-config/teardown ordering
│       ├── EglOffscreenSurface.kt   # 1×1 pbuffer so ARCore runs with no UI surface
│       ├── YuvToRgb.kt              # Stride-aware YUV→letterboxed float, no Bitmap
│       ├── YoloDetector.kt          # LiteRT; GPU fp32 if supported, else CPU int8
│       ├── YoloDecoder.kt           # Pure decode + NMS (unit-tested)
│       ├── DepthSampler.kt          # bbox/corridor median from acquireDepthImage16Bits
│       └── NavigationPolicy.kt      # Pure phrase/hysteresis/safety policy (unit-tested)
├── audio/                           # TTS (urgent vs queued), soundscape beeps, haptics
├── diagnostics/                     # DeviceDiagnostics + BenchmarkRunner (logcat VmDiag/VmBench)
└── camera/CameraCapture.kt          # CameraX still capture; unbinds for ARCore handoff
```

`server/` and `backend/VisionBackendClient.kt` are the previous HTTP-backend POC —
dormant, no longer referenced by the app, kept for comparison until the on-device
paths are field-proven.

## Navigation safety behavior (fixed phrases)

- Distances are only spoken when ARCore depth actually measured them; otherwise
  "distance unknown".
- "No obstacles detected within four meters" requires valid corridor depth — the app
  never says "path is clear".
- Tracking lost → beeps stop + "Hold the phone steady at chest height and walk slowly."
- Standing still → "I need a little movement to judge depth" (depth-from-motion needs parallax).
- Too dark → explicit warning; detections continue without distance claims.
- Thermal throttling drops the scan rate and says so; critical heat stops navigation.

## Benchmarks & device diagnostics (M3)

```
adb shell am start -n com.aroundme.app/.diagnostics.BenchmarkActivity   # debug builds
adb logcat -s VmDiag VmBench
```

Logs SOC model (Exynos 2200 vs Snapdragon 8 Gen 1), GPU-delegate verdict, and
median/p90/p99 for YOLO CPU-int8 vs GPU-fp16 plus Florence stage timings. Runtime
defaults (delegate choice, thread count, nav Hz) get frozen from these numbers.

## Known limitations / next pass

1. **Stock weights for now.** YOLO11s is COCO-only — it sees people/vehicles/furniture
   but *not* stairs, curbs, or holes yet. The fine-tuning pass (Colab/Kaggle: VizWiz
   LoRA for Florence-2, Roboflow hazard datasets for YOLO) is documented in the plan
   and slots in via `ModelRepository`'s manifest without app-code changes.
2. Describe latency on CPU is expected at 1.5–2.5 s end-to-end (verify with M3 on-device).
3. Depth-from-motion gives no distances while stationary and smears on fast movers —
   the policy already phrases around this, but field testing is pending.
4. ARCore in-app install flow is minimal: the app asks the user to install
   "Google Play Services for AR" rather than driving `requestInstall()` itself.
