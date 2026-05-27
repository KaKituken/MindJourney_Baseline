import argparse
import glob
import json
import os
import shutil


def main():
    parser = argparse.ArgumentParser(description="Sync MindCube SVC results from DATA_DISK into the repo for easier inspection.")
    parser.add_argument(
        "--source_root",
        default="/ssd3/jxhe_cache/mindjourney/custom_eval/mindcube_camera_svc",
    )
    parser.add_argument(
        "--dest_root",
        default="/home/jxhe/code/cv/3d_dense_ann/third_party/MindJourney/eval_results/mindcube_camera_svc",
    )
    parser.add_argument(
        "--run_pattern",
        default="run_*_beam_search_double_rank*",
    )
    args = parser.parse_args()

    os.makedirs(args.dest_root, exist_ok=True)

    for run_dir in sorted(glob.glob(os.path.join(args.source_root, args.run_pattern))):
        if not os.path.isdir(run_dir):
            continue
        run_name = os.path.basename(run_dir)
        dest_dir = os.path.join(args.dest_root, run_name)
        os.makedirs(dest_dir, exist_ok=True)

        for results_path in glob.glob(os.path.join(run_dir, "**", "results.json"), recursive=True):
            rel_dir = os.path.relpath(os.path.dirname(results_path), run_dir)
            out_dir = os.path.join(dest_dir, rel_dir)
            os.makedirs(out_dir, exist_ok=True)
            shutil.copy2(results_path, os.path.join(out_dir, "results.json"))

            with open(results_path, "r") as f:
                payload = json.load(f)
            compact = {
                "source_results_json": results_path,
                "current": payload.get("current"),
                "accuracy": payload.get("accuracy"),
                "skip_indices": payload.get("skip_indices", []),
                "progress": payload.get("progress", {}),
                "parsing_err_stats": payload.get("parsing_err_stats", {}),
            }
            with open(os.path.join(out_dir, "summary.json"), "w") as f:
                json.dump(compact, f, indent=2)


if __name__ == "__main__":
    main()
