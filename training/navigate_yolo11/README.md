# Navigate hazard fine-tune (YOLO11s)

Stock COCO weights can't see the hazards that matter most to a blind pedestrian:
**stairs, curbs, tactile paving, poles/bollards, barriers, holes**. This folder
retrains the Navigate detector on those classes while keeping person/vehicle
detection strong.

## How to run (no local GPU needed)

1. Open [hazard_finetune.ipynb](hazard_finetune.ipynb) in **Google Colab**
   (upload it, or GitHub → Open in Colab) or **Kaggle Notebooks**.
2. Turn on a GPU runtime (Colab: Runtime → Change runtime type → T4).
3. Paste your **Roboflow API key** into the config cell
   (free account: roboflow.com → Settings → API).
4. Run all cells. Dataset assembly ~30 min, training 1–3 h on a T4.
5. Download `hazard_model_artifacts.zip` (last cell does it automatically).

## Install the result into the app

Unzip and replace these three files in `app/src/main/assets/models/`, then rebuild:

```
yolo11s_fp32.tflite    (GPU delegate model)
yolo11s_int8.tflite    (CPU / thermal-fallback model)
labels.txt             (class list — the app reads severities from these names)
```

No Kotlin changes are needed: `YoloDetector` loads `labels.txt` at runtime and
`severityOf()` already treats `stairs_up/stairs_down/curb/hole/tactile_paving`
as DANGER (urgent voice + hazard haptics).

## Known caveats (documented in the notebook)

- **Generic "stairs" labels are mapped to `stairs_down`** — the conservative
  (more dangerous) reading. A relabeling pass that actually splits up/down
  makes the phrasing exact.
- Roboflow Universe dataset IDs drift; if a download is skipped, search
  universe.roboflow.com for a replacement and update the triple in the config
  cell. Stairs and curb coverage is the point of this pass — don't ship without them.
- **Safety gate before shipping:** per-class recall for `stairs_down` and
  `curb` ≥ 0.80 on the validation split (printed by the evaluation cell), and a
  physical test on real stairs in good and dim light.
- No public "overhang" data exists (head-height obstacles) — future
  self-collected dataset.

## Related follow-up (not in this folder yet)

`training/describe_florence2/` — VizWiz-Captions LoRA for the Describe feature
(hazard-first spatial phrasing). The Describe model already downloads from
`ModelRepository` with a pinned manifest, so its fine-tuned weights also swap
in without code changes.
