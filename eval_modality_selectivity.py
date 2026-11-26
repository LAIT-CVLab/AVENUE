"""
Evaluate Modality Preservation using Qwen3-Omni as an automated judge.

Assesses whether the non-edited modality is preserved after editing:
  - Category A (audio editing): checks if video is preserved (6 yes/no questions)
  - Category B (video editing): checks if audio is preserved (6 yes/no questions)

Usage:
    python eval_modality_preserve.py --worker-id 0 --total-workers 4

Output: results/modality_preserve/worker_<id>.jsonl  (streaming per-worker)
        results/modality_preserve.json               (aggregate, used for resume)

Each record:
{
    "key":           "<video_stem>_<sub_type>",
    "video_file":    "<video_stem>.mp4",
    "sub_type":      "A1" | ... | "B3",
    "model":         "<model_name>",
    "edit_category": "A" | "B",
    "score":         0-6 (int, count of [Yes] answers, or null),
    "response":      "<full model response>",
    "elapsed":       <seconds>
}
"""

import argparse
import json
import re
import time
import yaml
from pathlib import Path

from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

# ── Configuration (update these paths before running) ────────────────────────
MODEL_PATH   = ""   # e.g., "Qwen/Qwen3-Omni-30B-A3B-Instruct"
BENCH_JSON   = ""   # path to benchmark JSON
CONFIG_YAML  = ""   # path to path_configs.yaml
TEMPLATE_DIR = Path("score_template/modality_preserve")
SOURCE_DIR   = Path("")   # directory containing source video files
RESULTS_DIR  = Path("results/modality_preserve")

# Cat A: video preservation check (video input, audio stripped)
# Cat B: audio preservation check (audio input only)
TEMPLATE_MAP = {"A": "A.txt", "B": "B.txt"}
USE_AUDIO_IN_VIDEO = {"A": False, "B": False}

# Models whose audio files use .flac instead of .wav
AUDIO_FLAC_MODELS = set()


def get_audio_ext(model_name):
    return ".flac" if model_name in AUDIO_FLAC_MODELS else ".wav"


def build_eval_models(path_configs):
    """
    Cat A: models that perform audio editing (check video preservation).
    Cat B: models that perform video editing (check audio preservation).
    Returns {cat: {model_name: model_dir_path}}.
    """
    return {
        "A": {},  # e.g., {"ModelA": path_configs["A"]["ModelA"], ...}
        "B": {},
    }


# ── Model ────────────────────────────────────────────────────────────────────

def load_model():
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype="auto", device_map="auto",
        attn_implementation="flash_attention_2",
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
    return model, processor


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
    """Extract score from 'Total score: X / 6' or count [Yes] answers."""
    m = re.search(r'Total score[:\s]+(\d+)\s*/\s*6', response, re.IGNORECASE)
    if m:
        return int(m.group(1))
    yes_count = len(re.findall(r'-\s*\[Yes\]', response, re.IGNORECASE))
    if yes_count > 0:
        return yes_count
    return None


# ── Work distribution ────────────────────────────────────────────────────────

def build_work_list(samples, eval_models):
    work = []
    for cat in ["A", "B"]:
        for model_name in eval_models[cat]:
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
    parser = argparse.ArgumentParser(description="Modality Preservation evaluation")
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--total-workers", type=int, required=True)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = RESULTS_DIR / f"worker_{args.worker_id}.jsonl"
    aggregate_json = RESULTS_DIR.parent / "modality_preserve.json"
    done_set = load_done_set(aggregate_json)

    with open(BENCH_JSON) as f:
        samples = json.load(f)
    with open(CONFIG_YAML) as f:
        path_configs = yaml.safe_load(f)

    eval_models = build_eval_models(path_configs)
    templates = {
        cat: (TEMPLATE_DIR / TEMPLATE_MAP[cat]).read_text() for cat in ["A", "B"]
    }

    all_work = build_work_list(samples, eval_models)
    my_work = [w for i, w in enumerate(all_work) if i % args.total_workers == args.worker_id]
    print(f"[Worker {args.worker_id}/{args.total_workers}] "
          f"{len(my_work)}/{len(all_work)} items assigned")

    t0 = time.time()
    model, processor = load_model()
    print(f"Model loaded in {time.time() - t0:.1f}s\n")

    with open(out_jsonl, "a") as fout:
        for idx, (cat, model_name, sample) in enumerate(my_work):
            model_dir = Path(eval_models[cat][model_name])
            stem = Path(sample["video_file"]).stem
            sub_type = sample["sub_type"]
            key = f"{stem}_{sub_type}"

            if (key, model_name) in done_set:
                continue

            # Cat A: video comparison | Cat B: audio comparison
            if cat == "B":
                ext = get_audio_ext(model_name)
                audio_dir = Path(path_configs["audio"][model_name])
                source_path = str(
                    Path(path_configs["audio"]["source"]) / f"{stem}{ext}"
                )
                if not Path(source_path).exists():
                    source_path = str(
                        Path(path_configs["audio"]["source"]) / f"{stem}.wav"
                    )
                edited_path = str(audio_dir / f"{stem}_{sub_type}{ext}")
            else:
                source_path = str(SOURCE_DIR / sample["video_file"])
                edited_path = str(model_dir / f"{stem}_{sub_type}.mp4")

            if not Path(edited_path).exists():
                print(f"  [MISS] [{cat}][{model_name}] {key}")
                continue

            prompt = templates[cat].format(
                source_description=sample["source_description"],
                target_prompt=sample["target_prompt"],
                what_preserved=sample["what_preserved"],
            )
            conversation = build_conversation(
                prompt, source_path, edited_path, use_audio_only=(cat == "B"),
            )

            t_inf = time.time()
            try:
                response = run_inference(
                    model, processor, conversation, USE_AUDIO_IN_VIDEO[cat],
                )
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
                      f"{result['score']}/6 ({result['elapsed']}s) "
                      f"[{idx+1}/{len(my_work)}]")
            except Exception as e:
                print(f"  [ERR] [{cat}][{model_name}] {key}: {e}")

    print(f"\nDone. Total: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
