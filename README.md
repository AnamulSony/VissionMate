# AroundMe — Voice-First Scene Description for Blind Users

A POC Android app that lets blind users understand their surroundings on demand using the device camera and Google Gemini multimodal AI. **Fully voice-operated** — no screen interaction required.

---

## Setup

### 1. Get a Gemini API Key

1. Visit [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Sign in with a Google account and create a new API key.
3. Copy the key — you'll need it in the next step.

### 2. Configure `local.properties`

In the project root, copy the template and fill in your values:

```
cp local.properties.template local.properties
```

Edit `local.properties`:

```properties
sdk.dir=C:\Users\YourName\AppData\Local\Android\Sdk
GEMINI_API_KEY=AIza...your_key_here...
```

> **Never commit `local.properties`** — it is git-ignored. The API key is injected into `BuildConfig` at compile time.

### 3. Build & Run

1. Open `AroundMe/` in **Android Studio Hedgehog (2023.1.1)** or newer.
2. Let Gradle sync (it downloads dependencies automatically).
3. Connect a physical Android device (API 26+) via USB with USB debugging enabled.
4. Press **Run** (Shift+F10).

> **Note:** Speech recognition requires a physical device. The Android emulator does not support `SpeechRecognizer` reliably.

### 4. Grant Permissions

On first launch the app will request:
- **Camera** — for capturing frames
- **Microphone** — for voice commands

If denied, the app speaks instructions on how to re-enable them in Settings.

---

## Usage (Voice Commands)

| Say                          | What happens                                               |
|------------------------------|------------------------------------------------------------|
| "what's around me" / "describe" | Captures a frame and describes the scene               |
| "read this" / "read"         | Captures and reads all visible printed text                |
| "what's in front of me"      | Describes objects and hazards directly ahead               |
| "repeat"                     | Replays the last spoken response                           |
| "help"                       | Lists all available commands                               |
| "stop" / "cancel"            | Stops TTS immediately and returns to listening             |
| *any follow-up question*     | Answered against the last captured image                   |

**Fallback gesture:** Tap anywhere on the screen to start listening (useful in noisy environments).

---

## Project Structure

```
app/src/main/java/com/aroundme/app/
├── MainActivity.kt              # Single activity, permission handling, Compose UI
├── AroundMeViewModel.kt         # All app logic, state machine, command dispatch
├── audio/
│   ├── TextToSpeechEngine.kt    # TTS interface
│   ├── AndroidTtsEngine.kt      # Android TextToSpeech implementation
│   ├── SpeechRecognizerEngine.kt # STT interface
│   └── AndroidSpeechRecognizer.kt # Android SpeechRecognizer implementation
├── camera/
│   └── CameraCapture.kt         # CameraX frame capture
├── gemini/
│   ├── GeminiClient.kt          # Gemini API wrapper (generativeai SDK)
│   └── GeminiPrompts.kt         # All prompt templates (documented)
└── ui/theme/
    └── Theme.kt                 # Minimal dark Compose theme
```

---

## Gemini Prompt Design

See [GeminiPrompts.kt](app/src/main/java/com/aroundme/app/gemini/GeminiPrompts.kt) for all prompts with inline documentation.

Key design decisions:
- **Hazards first** — stairs, edges, traffic always mentioned before general description.
- **Low temperature (0.2)** — reduces hallucination, keeps model factual.
- **Max 256 tokens** — keeps responses to ~30–40 words, comfortable to listen to.
- **Explicit uncertainty instruction** — model says "possibly" rather than guessing.
- **Follow-up grounding** — same image resent with each follow-up question.

---

## Known Limitations & Next Steps

### Current Limitations
1. **TTS timing is estimated**, not event-driven. If the response is very long or very short, the "afterSpeak" callback may fire slightly early/late. A proper UtteranceProgressListener + coroutine channel would fix this.
2. **Single-activity lifecycle** — rotating the device or backgrounding briefly resets the camera binding. The last captured image (for follow-ups) is lost on process death.
3. **No offline mode** — Gemini requires internet. No graceful degradation to an on-device model.
4. **SpeechRecognizer language** defaults to device locale — may misfire on non-English devices.
5. **API key in BuildConfig** — for a real release, proxy through a backend to avoid key exposure in the APK.

### Next Steps (Priority Order)
1. Fix TTS callback with `UtteranceProgressListener` + `Channel<Unit>` suspend pattern.
2. Add Feature 3 "what's in front of me" with proper spatial language testing.
3. Add Follow-up Q&A persistence across rotations (store bitmap in `ViewModel` saved state or disk).
4. Currency and color identification (these map cleanly to new prompt templates).
5. Live narration mode: continuous frame captures every 3–5 s with change-detection to avoid repeating unchanged scenes.
6. Backend API key proxy for production distribution.
7. Whisper-based STT fallback for noisy environments.
# VissionMate
