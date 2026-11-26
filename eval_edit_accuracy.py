"""
Evaluate Edit Accuracy using Qwen3-Omni as an automated judge.

Assesses whether intended edits were correctly applied while preserving
unrelated elements. Covers all three edit categories:
  - Category A (audio editing): compares source/edited audio
  - Category B (video editing): compares source/edited video
  - Category C (joint AV editing): compares source/edited video with audio

Usage:
    python eval_edit_accuracy.py --worker-id 0 --total-workers 4

Output: results/edit_accuracy/worker_<id>.jsonl  (streaming per-worker)
        results/edit_accuracy.json               (aggregate, used for resume)

Each record:
{
    "key":           "<video_stem>_<sub_type>",   e.g. "abc123_000030_A1"
    "video_file":    "<video_stem>.mp4",
    "sub_type":      "A1" | "A2" | ... | "C6",
    "model":         "<model_name>",
    "edit_category": "A" | "B" | "C",
    "score":         1-5 (int or null if parse failed),
    "response":      "<full model response>",
    "elapsed":       <seconds>
}
"""

import argparse
import json
import re
import signal
import time
import yaml
from pathlib import Path

from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

# ── Configuration (update these paths before running) ────────────────────────
MODEL_PATH   = ""   # e.g., "Qwen/Qwen3-Omni-30B-A3B-Instruct"
BENCH_JSON   = ""   # path to benchmark JSON
CONFIG_YAML  = ""   # path to path_configs.yaml (model output directories)
TEMPLATE_DIR = Path("score_template/edit_accuracy")
SOURCE_DIR   = Path("")   # directory containing source video files
RESULTS_DIR  = Path("results/edit_accuracy")

INFERENCE_TIMEOUT = 300  # seconds

EVAL_MODELS = {
    "A": [],  # e.g., ["ModelA", "ModelB", ...]
    "B": [],
    "C": [],
}

# Whether to feed audio track from video to the model
USE_AUDIO_IN_VIDEO = {"A": False, "B": False, "C": True}

# Models whose audio files use .flac instead of .wav
AUDIO_FLAC_MODELS = set()


def get_audio_ext(model_name):
    return ".flac" if model_name in AUDIO_FLAC_MODELS else ".wav"


# ── Model ────────────────────────────────────────────────────────────────────

def load_model():
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype="auto", device_map="auto",
        attn_implementation="flash_attention_2",
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
    return model, processor


class InferenceTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise InferenceTimeout(f"Inference exceeded {INFERENCE_TIMEOUT}s")


def run_inference(model, processor, conversation, use_audio_in_video):
    text = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False,
    )
    audios, images, videos = process_mm_info(
        conversation, use_audio_in_video=use_audio_in_video,
    )
    inputs = processor(
        text=text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True,
        use_audio_in_video=use_audio_in_video,
    )
    inputs = inputs.to(model.device).to(model.dtype)

    raw = model.generate(
        **inputs, return_audio=False,
        use_audio_in_video=use_audio_in_video,
        thinker_return_dict_in_generate=True,
    )
    output = raw[0] if isinstance(raw, tuple) else raw
    output_ids = output.sequences if hasattr(output, "sequences") else output
    return processor.batch_decode(
        output_ids[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )[0]


# ── Prompt construction ──────────────────────────────────────────────────────

def build_conversation(template_text, source_path, edited_path, use_audio_only=False):
    """Replace two (attached) markers with source and edited media."""
    parts = template_text.split("(attached)")
    content = []
    media_paths = [source_path, edited_path]
    media_type = "audio" if use_audio_only else "video"

    for i, part in enumerate(parts):
        if part:
            content.append({"type": "text", "text": part})
        if i < len(media_paths):
            content.append({"type": media_type, media_type: media_paths[i]})

    return [{"role": "user", "content": content}]


def extract_score(response):
    """Extract score (1-5) from model response."""
    for pattern in [
        r'\(\d+\)\s*Score[:\s]+\[?([1-5])\]?',
        r'Score[:\s]+\[?([1-5])\]?',
        r'\b([1-5])\s*/\s*5\b',
    ]:
        m = re.findall(pattern, response, re.IGNORECASE)
        if m:
            return int(m[-1])
    return None


# ── Work distribution ────────────────────────────────────────────────────────

def build_work_list(samples):
    work = []
    for cat in ["A", "B", "C"]:
        for model_name in EVAL_MODELS[cat]:
            for sample in samples:
                if sample["edit_category"] == cat:
                    work.append((cat, model_name, sample))
    return work


def load_done_set(path):
    """Load completed (key, model) pairs for resumption."""
    done = set()
    if path.exists():
        for r in json.loads(path.read_text()):
            done.add((r["key"], r["model"]))
    return done


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Edit Accuracy evaluation")
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--total-workers", type=int, required=True)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = RESULTS_DIR / f"worker_{args.worker_id}.jsonl"
    aggregate_json = RESULTS_DIR.parent / "edit_accuracy.json"
    done_set = load_done_set(aggregate_json)

    with open(BENCH_JSON) as f:
        samples = json.load(f)
    with open(CONFIG_YAML) as f:
        path_configs = yaml.safe_load(f)

    templates = {
        cat: (TEMPLATE_DIR / f"{cat}.txt").read_text() for cat in ["A", "B", "C"]
    }

    all_work = build_work_list(samples)
    my_work = [w for i, w in enumerate(all_work) if i % args.total_workers == args.worker_id]
    print(f"[Worker {args.worker_id}/{args.total_workers}] "
          f"{len(my_work)}/{len(all_work)} items assigned")

    t0 = time.time()
    model, processor = load_model()
    print(f"Model loaded in {time.time() - t0:.1f}s\n")

    signal.signal(signal.SIGALRM, _timeout_handler)

    with open(out_jsonl, "a") as fout:
        for idx, (cat, model_name, sample) in enumerate(my_work):
            stem = Path(sample["video_file"]).stem
            sub_type = sample["sub_type"]
            key = f"{stem}_{sub_type}"

            if (key, model_name) in done_set:
                continue

            # Resolve source and edited paths
            if cat == "A":
                ext = get_audio_ext(model_name)
                audio_dir = Path(path_configs["audio"][model_name])
                source_path = str(Path(path_configs["audio"]["source"]) / f"{stem}{ext}")
                if not Path(source_path).exists():
                    source_path = str(
                        Path(path_configs["audio"]["source"]) / f"{stem}.wav"
                    )
                edited_path = str(audio_dir / f"{stem}_{sub_type}{ext}")
            else:
                model_dir = Path(path_configs[cat][model_name])
                source_path = str(SOURCE_DIR / sample["video_file"])
                edited_path = str(model_dir / f"{stem}_{sub_type}.mp4")

            if not Path(edited_path).exists():
                print(f"  [MISS] [{cat}][{model_name}] {key}")
                continue

            prompt = templates[cat].format(
                source_description=sample["source_description"],
                target_prompt=sample["target_prompt"],
                what_changed=sample["what_changes"],
                what_preserved=sample["what_preserved"],
            )
            conversation = build_conversation(
                prompt, source_path, edited_path, use_audio_only=(cat == "A"),
            )

            t_inf = time.time()
            signal.alarm(INFERENCE_TIMEOUT)
            try:
                response = run_inference(
                    model, processor, conversation, USE_AUDIO_IN_VIDEO[cat],
                )
                signal.alarm(0)
                result = {
                    "key": key,
                    "video_file": sample["video_file"],
                    "sub_type": sub_type,
                    "model": model_name,
                    "edit_category": cat,
                    "score": extract_score(response),
                    "response": response,
                    "elapsed": round(time.time() - t_inf, 2),
                }
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                print(f"  [OK] [{cat}][{model_name}] {key} -> "
                      f"{result['score']} ({result['elapsed']}s) "
                      f"[{idx+1}/{len(my_work)}]")
            except InferenceTimeout:
                signal.alarm(0)
                print(f"  [TIMEOUT] [{cat}][{model_name}] {key}")
            except Exception as e:
                signal.alarm(0)
                print(f"  [ERR] [{cat}][{model_name}] {key}: {e}")

    print(f"\nDone. Total: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
