import argparse
import json
import os
import re
import sys
from datetime import datetime
from typing import List


def parse_args():
    parser = argparse.ArgumentParser(description="Run MindJourney baseline on a custom MindCube-style annotation file.")
    parser.add_argument(
        "--annotation_json",
        type=str,
        required=True,
        help="Path to the custom annotation JSON.",
    )
    parser.add_argument(
        "--cache_root",
        type=str,
        default="/ssd3/jxhe_cache/mindjourney/custom_eval/mindcube_camera",
        help="Directory for converted inputs and evaluation outputs.",
    )
    parser.add_argument(
        "--num_questions",
        type=int,
        default=1,
        help="Number of questions to evaluate.",
    )
    parser.add_argument(
        "--vlm_model_name",
        type=str,
        default="gemini-3-flash-preview",
        choices=["gpt-4o", "gpt-4.1", "o4-mini", "o1", "OpenGVLab/InternVL3-8B", "OpenGVLab/InternVL3-14B", "gemini-3-flash-preview"],
        help="MindJourney VLM backend to use when credentials / local weights are available.",
    )
    parser.add_argument(
        "--mock_vlm",
        type=str,
        default="auto",
        choices=["auto", "always", "never"],
        help="Use a mock VLM fallback when no real backend is configured.",
    )
    parser.add_argument(
        "--mock_answer_policy",
        type=str,
        default="first",
        choices=["first"],
        help="Mock answer policy. 'first' is enough for a smoke test.",
    )
    return parser.parse_args()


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
            label, _, text = option.partition(".")
            answer_map[label.strip()] = option.strip()
        if answer_letter not in answer_map:
            raise ValueError(f"Answer {answer_letter} not found in options for problem {item['problem_id']}")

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


def should_use_mock(mock_vlm: str) -> bool:
    if mock_vlm == "always":
        return True
    if mock_vlm == "never":
        return False
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return False
    has_azure_key = bool(os.environ.get("AZURE_OPENAI_API_KEY"))
    has_azure_endpoint = bool(os.environ.get("AZURE_OPENAI_ENDPOINT"))
    return not (has_azure_key and has_azure_endpoint)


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


def install_mock_vlm_if_needed(use_mock: bool):
    if not use_mock:
        return

    import pipelines.pipeline_baseline as pipeline_baseline

    class MockVLMWrapper:
        def __init__(self, model_name, qa_model_name=None):
            self.model_name = model_name
            self.qa_model_name = qa_model_name
            self.curr_prompt = None
            self.answer_choices = None

        def format_prompt(self, prompt_type, question, answer_choices, images, action_consequences=None, sys_prompt=None):
            self.answer_choices = answer_choices
            self.curr_prompt = {
                "prompt_type": prompt_type,
                "question": question,
                "answer_choices": answer_choices,
                "images": images,
            }
            return "You are a mock VLM used for smoke testing.", "Mock prompt content."

        def run_prompt(self, prompt_type, system_prompt, content):
            choice = self.answer_choices[0]
            return f"Mock VLM fallback for smoke testing.\n{choice}"

    pipeline_baseline.VLMWrapper = MockVLMWrapper


def install_gemini_vlm_if_needed(model_name: str):
    if not model_name.startswith("gemini"):
        return

    import pipelines.pipeline_baseline as pipeline_baseline
    from google import genai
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
            self.curr_prompt = {
                "prompt_type": prompt_type,
                "question": question,
                "answer_choices": answer_choices,
                "images": images,
            }
            prompt = f"{sys_prompt}\n\n{content_to_text(question, answer_choices)}"
            return sys_prompt, {"prompt": prompt, "images": images}

        def run_prompt(self, prompt_type, system_prompt, content):
            contents: List[object] = [content["prompt"]]
            for image_path in content["images"]:
                if image_path is None:
                    continue
                with Image.open(image_path) as image:
                    contents.append(image.convert("RGB").copy())
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
            )
            text = getattr(response, "text", None)
            if text:
                return text
            candidates = getattr(response, "candidates", None) or []
            parts = []
            for candidate in candidates:
                candidate_content = getattr(candidate, "content", None)
                for part in getattr(candidate_content, "parts", None) or []:
                    if getattr(part, "text", None):
                        parts.append(part.text)
            if parts:
                return "\n".join(parts)
            raise ValueError("Gemini returned an empty response.")

    def content_to_text(question: str, answer_choices: List[str]) -> str:
        lines = [
            "Answer the multiple-choice visual question.",
            f"Question: {question}",
            "Choices:",
        ]
        lines.extend(answer_choices)
        lines.append("Reply with the full selected option on the last line.")
        return "\n".join(lines)

    pipeline_baseline.VLMWrapper = GeminiVLMWrapper


def run_pipeline(args, input_dir: str, output_dir: str, use_mock: bool):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import pipelines.pipeline_baseline as pipeline_baseline

    install_gemini_vlm_if_needed(args.vlm_model_name)
    install_mock_vlm_if_needed(use_mock)

    os.makedirs(output_dir, exist_ok=True)
    old_argv = sys.argv[:]
    try:
        sys.argv = [
            "pipeline_baseline.py",
            "--vlm_model_name", args.vlm_model_name,
            "--vlm_qa_model_name", "None",
            "--num_questions", str(args.num_questions),
            "--output_dir", output_dir,
            "--input_dir", input_dir,
            "--question_type", "None",
            "--max_images", "2",
            "--max_tries_gpt", "1",
            "--split", "val",
            "--num_question_chunks", "1",
            "--question_chunk_idx", "0",
            "--task", "img2trajvid_s-prob",
            "--replace_or_include_input", "True",
            "--cfg", "4.0",
            "--guider", "1",
            "--L_short", "576",
            "--num_targets", "8",
            "--use_traj_prior", "True",
            "--chunk_strategy", "interp",
        ]
        os.environ.setdefault("WORLD_MODEL_TYPE", "svc")
        pipeline = pipeline_baseline.PipelineBase()
        pipeline.run()
    finally:
        sys.argv = old_argv


def main():
    args = parse_args()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    load_env_file(os.path.join(repo_root, ".env"))
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    input_dir = os.path.join(args.cache_root, "converted_input")
    run_dir = os.path.join(args.cache_root, f"run_{timestamp}")

    converted_path = convert_annotation(args.annotation_json, input_dir)
    use_mock = should_use_mock(args.mock_vlm)
    run_pipeline(args, input_dir, run_dir, use_mock)

    results_path = os.path.join(run_dir, "results.json")
    summary = {
        "converted_input": converted_path,
        "results_json": results_path,
        "used_mock_vlm": use_mock,
        "num_questions_requested": args.num_questions,
    }
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            summary["results"] = json.load(f)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
