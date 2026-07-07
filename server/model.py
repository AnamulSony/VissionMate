"""
Small vision-language model wrapper for VisionMate.

Model: HuggingFaceTB/SmolVLM-500M-Instruct (~507M params, Apache-2.0, CPU-friendly).
Swap via the MODEL_ID env var — HuggingFaceTB/SmolVLM-256M-Instruct is smaller/faster,
HuggingFaceTB/SmolVLM2-2.2B-Instruct is larger/higher-quality if a GPU is available.

Prompt design note: unlike Gemini, this model has ~500M parameters and cannot follow
long, multi-clause rule lists ("hazards first, then direction, then distance, cap at
N sentences..." in one prompt) — it degrades to short, generic, even repetitive output
(verified empirically). Short, single-idea prompts produce genuinely detailed, accurate
descriptions instead. So the "hazard-first / spoken-length" behavior from the original
Gemini prompts is kept as a single extra clause per prompt, and response length is
capped deterministically in `_trim_to_sentences` rather than relied on the model to
self-limit. Greedy decoding (do_sample=False) replaces "low temperature" to keep answers
factual and reduce hallucination.
"""

import os
import re

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = os.environ.get("MODEL_ID", "HuggingFaceTB/SmolVLM-500M-Instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DESCRIBE_PROMPT = (
    "Describe this scene in a few sentences for a blind person. Mention people or "
    "hazards like stairs and obstacles first, then the general setting."
)

READ_TEXT_PROMPT = (
    "What text, if any, is visible in this image? Read it exactly, or say there is no text."
)

NAVIGATE_PROMPT = (
    "Describe what is directly ahead in this image for a blind person, including any "
    "people, obstacles, or hazards like stairs, and roughly how far away they are. "
    "If the path looks clear, say so."
)


def ask_prompt(question: str) -> str:
    return (
        "Answer this question about the image in one or two short spoken sentences, "
        f"based only on what is visible. Question: {question}"
    )


_SENTENCE_RE = re.compile(r"[^.!?]*[.!?]")


def _trim_to_sentences(text: str, max_sentences: int) -> str:
    """Keep only the first N complete sentences (drops a truncated trailing fragment)."""
    sentences = _SENTENCE_RE.findall(text.strip())
    if not sentences:
        return text.strip()
    return " ".join(s.strip() for s in sentences[:max_sentences])


class VisionModel:
    def __init__(self) -> None:
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
        ).to(DEVICE)
        self.model.eval()

    @torch.inference_mode()
    def _generate(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=chat_prompt, images=[image], return_tensors="pt").to(DEVICE)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return text.rsplit("Assistant:", 1)[-1].strip()

    def describe(self, image: Image.Image) -> str:
        raw = self._generate(image, DESCRIBE_PROMPT, max_new_tokens=140)
        return _trim_to_sentences(raw, max_sentences=3)

    def read_text(self, image: Image.Image) -> str:
        return self._generate(image, READ_TEXT_PROMPT, max_new_tokens=120)

    def navigate(self, image: Image.Image) -> str:
        raw = self._generate(image, NAVIGATE_PROMPT, max_new_tokens=120)
        return _trim_to_sentences(raw, max_sentences=3)

    def ask(self, image: Image.Image, question: str) -> str:
        raw = self._generate(image, ask_prompt(question), max_new_tokens=60)
        return _trim_to_sentences(raw, max_sentences=2)
