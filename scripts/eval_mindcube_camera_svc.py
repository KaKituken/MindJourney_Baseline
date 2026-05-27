import argparse
import shutil
import json
import os
import re
import sys
import time
from datetime import datetime
from typing import List


def parse_args():
    parser = argparse.ArgumentParser(description="Run MindJourney SVC pipeline on a custom MindCube-style annotation file.")
    parser.add_argument("--annotation_json", type=str, required=True)
    parser.add_argument("--cache_root", type=str, default="/ssd3/jxhe_cache/mindjourney/custom_eval/mindcube_camera_svc")
    parser.add_argument("--summary_root", type=str, default=None)
    parser.add_argument("--num_questions", type=int, default=31)
    parser.add_argument("--vlm_model_name", type=str, default="gemini-3-flash-preview")
    parser.add_argument("--max_steps_per_question", type=int, default=3)
    parser.add_argument("--num_beams", type=int, default=2)
    parser.add_argument("--num_top_candidates", type=int, default=18)
    parser.add_argument("--max_inference_batch_size", type=int, default=1)
    parser.add_argument("--num_frames", type=int, default=21)
    parser.add_argument("--frame_interval", type=int, default=3)
    parser.add_argument("--sampling_interval_angle", type=int, default=3)
    parser.add_argument("--sampling_interval_meter", type=float, default=0.25)
    parser.add_argument("--max_tries_gpt", type=int, default=5)
    parser.add_argument("--num_question_chunks", type=int, default=1)
    parser.add_argument("--question_chunk_idx", type=int, default=0)
    parser.add_argument("--gpu", type=str, default="0")
    return parser.parse_args()


def load_env_file(env_path: str):
    if not os.path.exists(env_path):
        return
    with open(env_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def extract_answer_letter(solution: str) -> str:
    match = re.search(r"<answer>\s*([A-Z])\s*</answer>", solution)
    if not match:
        raise ValueError(f"Cannot parse answer from solution: {solution}")
    return match.group(1)


def convert_annotation(annotation_json: str, output_dir: str) -> str:
    with open(annotation_json, "r") as f:
        data = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    converted = []
    for item in data:
        answer_letter = extract_answer_letter(item["solution"])
        answer_map = {}
        for option in item["options"]:
            label, _, _ = option.partition(".")
            answer_map[label.strip()] = option.strip()
        converted.append(
            {
                "database_idx": item["problem_id"],
                "question_type": "ego_movement",
                "question": item["problem"],
                "answer_choices": [opt.strip() for opt in item["options"]],
                "correct_answer": answer_map[answer_letter],
                "img_paths": item["path"],
                "source_annotation": annotation_json,
            }
        )

    converted_path = os.path.join(output_dir, "val.json")
    with open(converted_path, "w") as f:
        json.dump(converted, f, indent=2)
    return converted_path


def install_gemini_vlm(pipeline_baseline_module):
    from google import genai
    from google.genai import errors as genai_errors
    from PIL import Image

    class GeminiVLMWrapper:
        def __init__(self, model_name, qa_model_name=None):
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Missing GEMINI_API_KEY or GOOGLE_API_KEY for Gemini inference.")
            self.client = genai.Client(api_key=api_key)
            self.model_name = model_name
            self.qa_model_name = qa_model_name
            self.curr_prompt = None

        def format_prompt(self, prompt_type, question, answer_choices, images, action_consequences=None, sys_prompt=None):
            lines: List[str] = [
                sys_prompt or "You are a multimodal assistant.",
                "",
                f"Question: {question}",
                "Choices:",
            ]
            lines.extend(answer_choices)
            if action_consequences:
                lines.append("")
                lines.append("Candidate action consequences:")
                for item in action_consequences:
                    if isinstance(item, str):
                        lines.append(item)
                    else:
                        lines.append(str(item))
            lines.append("")
            lines.append("Reply with the full selected option on the last line.")
            prompt = "\n".join(lines)
            self.curr_prompt = {
                "prompt_type": prompt_type,
                "question": question,
                "answer_choices": answer_choices,
                "images": images,
                "action_consequences": action_consequences,
            }
            return sys_prompt, {"prompt": prompt, "images": images}

        def run_prompt(self, prompt_type, system_prompt, content):
            contents: List[object] = [content["prompt"]]
            for image_path in content["images"]:
                if image_path is None:
                    continue
                with Image.open(image_path) as image:
                    contents.append(image.convert("RGB").copy())
            max_attempts = 6
            base_sleep = 2.0
            last_exc = None
            for attempt in range(max_attempts):
                try:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=contents,
                    )
                    text = getattr(response, "text", None)
                    if text:
                        return text
                    chunks = []
                    for candidate in getattr(response, "candidates", None) or []:
                        c = getattr(candidate, "content", None)
                        for part in getattr(c, "parts", None) or []:
                            if getattr(part, "text", None):
                                chunks.append(part.text)
                    if chunks:
                        return "\n".join(chunks)
                    raise ValueError("Gemini returned an empty response.")
                except genai_errors.ServerError as exc:
                    last_exc = exc
                    if attempt == max_attempts - 1:
                        raise
                    sleep_s = base_sleep * (2 ** attempt)
                    print(f"[Gemini retry] ServerError on attempt {attempt + 1}/{max_attempts}: {exc}. Sleeping {sleep_s:.1f}s")
                    time.sleep(sleep_s)
                except Exception as exc:
                    status_code = getattr(exc, "status_code", None)
                    if status_code not in (429, 500, 503):
                        raise
                    last_exc = exc
                    if attempt == max_attempts - 1:
                        raise
                    sleep_s = base_sleep * (2 ** attempt)
                    print(f"[Gemini retry] status={status_code} on attempt {attempt + 1}/{max_attempts}. Sleeping {sleep_s:.1f}s")
                    time.sleep(sleep_s)
            raise last_exc

    pipeline_baseline_module.VLMWrapper = GeminiVLMWrapper


def run_pipeline(args, input_dir: str, output_dir: str):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    pipelines_dir = os.path.join(repo_root, "pipelines")
    for path in [repo_root, pipelines_dir]:
        if path not in sys.path:
            sys.path.insert(0, path)

    import pipeline_baseline
    import pipeline_svc_scaling_spatial_beam_search as pipeline_svc

    install_gemini_vlm(pipeline_baseline)

    os.makedirs(output_dir, exist_ok=True)
    old_argv = sys.argv[:]
    try:
        sys.argv = [
            "pipeline_svc_scaling_spatial_beam_search.py",
            "--vlm_model_name", args.vlm_model_name,
            "--vlm_qa_model_name", "None",
            "--num_questions", str(args.num_questions),
            "--output_dir", output_dir,
            "--input_dir", input_dir,
            "--scaling_strategy", "beam_search_double_rank",
            "--question_type", "None",
            "--helpful_score_threshold", "8",
            "--exploration_score_threshold", "8",
            "--max_images", "2",
            "--sampling_interval_angle", str(args.sampling_interval_angle),
            "--sampling_interval_meter", str(args.sampling_interval_meter),
            "--fixed_rotation_magnitudes", "27",
            "--fixed_forward_magnitudes", "0.75",
            "--max_steps_per_question", str(args.max_steps_per_question),
            "--num_top_candidates", str(args.num_top_candidates),
            "--num_beams", str(args.num_beams),
            "--max_tries_gpt", str(args.max_tries_gpt),
            "--num_frames", str(args.num_frames),
            "--frame_interval", str(args.frame_interval),
            "--max_inference_batch_size", str(args.max_inference_batch_size),
            "--split", "val",
            "--num_question_chunks", str(args.num_question_chunks),
            "--question_chunk_idx", str(args.question_chunk_idx),
            "--task", "img2trajvid_s-prob",
            "--replace_or_include_input", "True",
            "--cfg", "4.0",
            "--guider", "1",
            "--L_short", "576",
            "--num_targets", "8",
            "--use_traj_prior", "True",
            "--chunk_strategy", "interp",
        ]
        os.environ["WORLD_MODEL_TYPE"] = "svc"
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        pipeline = pipeline_svc.SpatialVQAPipelineSVC()
        pipeline.run()
    finally:
        sys.argv = old_argv


def main():
    args = parse_args()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    load_env_file(os.path.join(repo_root, ".env"))
    os.environ.setdefault("HF_HOME", "/ssd3/jxhe_cache/huggingface")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/ssd3/jxhe_cache/huggingface")
    if args.summary_root is None:
        args.summary_root = os.path.join(repo_root, "eval_results", "mindcube_camera_svc")
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    input_dir = os.path.join(args.cache_root, "converted_input")
    run_dir = os.path.join(args.cache_root, f"run_{timestamp}")

    converted_path = convert_annotation(args.annotation_json, input_dir)
    run_pipeline(args, input_dir, run_dir)

    results_dir = f"{run_dir}_beam_search_double_rank"
    if args.num_question_chunks > 1:
        results_dir = os.path.join(f"{results_dir}_qc{args.num_question_chunks}", f"question_chunk_{args.question_chunk_idx}")
    results_path = os.path.join(results_dir, "results.json")
    summary = {
        "converted_input": converted_path,
        "results_json": results_path,
        "num_questions_requested": args.num_questions,
        "gpu": args.gpu,
    }
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            summary["results"] = json.load(f)

    os.makedirs(args.summary_root, exist_ok=True)
    summary_name = f"run_{timestamp}"
    if args.num_question_chunks > 1:
        summary_name += f"_chunk{args.question_chunk_idx}"
    summary_dir = os.path.join(args.summary_root, summary_name)
    os.makedirs(summary_dir, exist_ok=True)

    with open(os.path.join(summary_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if os.path.exists(results_path):
        shutil.copy2(results_path, os.path.join(summary_dir, "results.json"))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
