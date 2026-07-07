# VisionMate ML Backend

A small self-hosted vision-language model server that replaces the Gemini cloud API.
No API key, no per-request cost, and it runs fine on a CPU-only machine.

**Model:** [`HuggingFaceTB/SmolVLM-500M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct)
— 507M params, Apache-2.0, ~1GB download, one image + short prompt runs in a few
seconds on a modern 4-core CPU. It handles all four app features (scene description,
text reading, navigation hints, follow-up Q&A) through prompting, the same way the
original Gemini integration did — see `model.py` for the prompts.

## Setup

```bash
cd server
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

First run downloads the model (~1GB) from Hugging Face into `~/.cache/huggingface`
— after that it's fully offline.

## Run

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Test it:

```bash
curl -X POST http://localhost:8000/describe -F "image=@test.jpg"
curl -X POST http://localhost:8000/ask -F "image=@test.jpg" -F "question=What color is the door?"
```

## Connecting the Android app

The app needs to reach this server over HTTP. Set `ML_SERVER_URL` in the project's
`local.properties` (see the root README):

- **Emulator:** `http://10.0.2.2:8000/` (special alias for the host machine)
- **Physical device, same Wi-Fi:** `http://<this-PC's-LAN-IP>:8000/` — find it with
  `ipconfig` (Windows) and make sure the port isn't blocked by a firewall
- **Physical device over USB:** `adb reverse tcp:8000 tcp:8000`, then use
  `http://127.0.0.1:8000/`

## Swapping the model

Set the `MODEL_ID` env var before starting uvicorn:

- `HuggingFaceTB/SmolVLM-256M-Instruct` — smaller/faster, lower quality captions
- `HuggingFaceTB/SmolVLM2-2.2B-Instruct` — noticeably better quality, needs a GPU
  (or expect ~10x slower CPU inference) — set `device_map="auto"` and install a
  CUDA build of `torch` if you go this route

## Endpoints

| Method | Path         | Body                                  | Response          |
|--------|--------------|----------------------------------------|-------------------|
| GET    | `/health`    | —                                      | `{status, model}` |
| POST   | `/describe`  | multipart `image`                      | `{text}`          |
| POST   | `/read-text` | multipart `image`                      | `{text}`          |
| POST   | `/navigate`  | multipart `image`                      | `{text}`          |
| POST   | `/ask`       | multipart `image`, form field `question`| `{text}`          |
