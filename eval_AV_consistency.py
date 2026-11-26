"""
Evaluate Audio-Visual Consistency using Qwen3-Omni as an automated judge.

Assesses whether the audio and visual tracks in edited videos are coherent
and well-synchronized. Only applies to Category C (joint AV editing).

Usage:
    python eval_AV_consistency.py --worker-id 0 --total-workers 4

Output: results/AV_consistency/worker_<id>.jsonl  (streaming per-worker)
        results/AV_consistency.json               (aggregate, used for resume)

Each record:
{
    "key":           "<video_stem>_<sub_type>",
    "video_file":    "<video_stem>.mp4",
    "sub_type":      "C1" | "C2" | ... | "C6",
    "model":         "<model_name>",
    "edit_category": "C",
    "score":         1-5 (int or null if parse failed),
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
MODEL_PATH    = ""   # e.g., "Qwen/Qwen3-Omni-30B-A3B-Instruct"
BENCH_JSON    = ""   # path to benchmark JSON
CONFIG_YAML   = ""   # path to path_configs.yaml
TEMPLATE_PATH = Path("score_template/AV_consistency/C.txt")
RESULTS_DIR   = Path("results/AV_consistency")

C_MODELS = []  # e.g., ["ModelA", "ModelB", ...]


# ── Model ────────────────────────────────────────────────────────────────────

def load_model():
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype="auto", device_map="auto",
        attn_implementation="flash_attention_2",
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
    return model, processor


def run_inference(model, processor, conversation):
    text = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False,
    )
    audios, images, videos = process_mm_info(
        conversation, use_audio_in_video=True,
    )
    inputs = processor(
        text=text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=True,
    )
    inputs = inputs.to(model.device).to(model.dtype)

    raw = model.generate(
        **inputs, return_audio=False,
        use_audio_in_video=True,
        thinker_return_dict_in_generate=True,
    )
    output = raw[0] if isinstance(raw, tuple) else raw
    output_ids = output.sequences if hasattr(output, "sequences") else output
    return processor.batch_decode(
        output_ids[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )[0]


# ── Prompt construction ──────────────────────────────────────────────────────

def build_conversation(template_text, edited_path):
    """Replace single (attached) marker with the edited video."""
    parts = template_text.split("(attached)")
    content = []
    for i, part in enumerate(parts):
        if part:
            content.append({"type": "text", "text": part})
        if i == 0:
            content.append({"type": "video", "video": edited_path})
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
    c_samples = [s for s in samples if s["edit_category"] == "C"]
    return [(model_name, sample) for model_name in C_MODELS for sample in c_samples]


def load_done_set(path):
    """Load completed (key, model) pairs for resumption."""
    done = set()
    if path.exists():
        for r in json.loads(path.read_text()):
            done.add((r["key"], r["model"]))
    return done


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AV Consistency evaluation")
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--total-workers", type=int, required=True)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = RESULTS_DIR / f"worker_{args.worker_id}.jsonl"
    aggregate_json = RESULTS_DIR.parent / "AV_consistency.json"
    done_set = load_done_set(aggregate_json)

    with open(BENCH_JSON) as f:
        samples = json.load(f)
    with open(CONFIG_YAML) as f:
        path_configs = yaml.safe_load(f)

    template = TEMPLATE_PATH.read_text()

    all_work = build_work_list(samples)
    my_work = [w for i, w in enumerate(all_work) if i % args.total_workers == args.worker_id]
    print(f"[Worker {args.worker_id}/{args.total_workers}] "
          f"{len(my_work)}/{len(all_work)} items assigned")

    t0 = time.time()
    model, processor = load_model()
    print(f"Model loaded in {time.time() - t0:.1f}s\n")

    with open(out_jsonl, "a") as fout:
        for idx, (model_name, sample) in enumerate(my_work):
            model_dir = Path(path_configs["C"][model_name])
            stem = Path(sample["video_file"]).stem
            sub_type = sample["sub_type"]
            key = f"{stem}_{sub_type}"

            if (key, model_name) in done_set:
                continue

            edited_path = str(model_dir / f"{stem}_{sub_type}.mp4")
            if not Path(edited_path).exists():
                print(f"  [MISS] [C][{model_name}] {key}")
                continue

            prompt = template.format(what_changed=sample["what_changes"])
            conversation = build_conversation(prompt, edited_path)

            t_inf = time.time()
            try:
                response = run_inference(model, processor, conversation)
                result = {
                    "key": key,
                    "video_file": sample["video_file"],
                    "sub_type": sub_type,
                    "model": model_name,
                    "edit_category": "C",
                    "score": extract_score(response),
                    "response": response,
                    "elapsed": round(time.time() - t_inf, 2),
                }
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                print(f"  [OK] [C][{model_name}] {key} -> "
                      f"{result['score']} ({result['elapsed']}s) "
                      f"[{idx+1}/{len(my_work)}]")
            except Exception as e:
                print(f"  [ERR] [C][{model_name}] {key}: {e}")

    print(f"\nDone. Total: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
