export PYTHONPATH=$PYTHONPATH:./
export MINDJOURNEY_CACHE_ROOT="${MINDJOURNEY_CACHE_ROOT:-/ssd3/jxhe_cache/mindjourney}"

annotation_json="${ANNOTATION_JSON:-/home/jxhe/code/cv/3d_dense_ann/data_processor/Qwen3-VL/qwen-vl-finetune/evaluation/annotation/eval_mindcube_tiny_no_text_shuffled_camera.json}"
chunk_id="${1:-0}"
gpu_id="${2:-0}"

num_questions=31
vlm_model_name="${VLM_MODEL_NAME:-gemini-3-flash-preview}"
num_question_chunks=5

cmd="python scripts/eval_mindcube_camera_svc.py \
  --annotation_json $annotation_json \
  --cache_root $MINDJOURNEY_CACHE_ROOT/custom_eval/mindcube_camera_svc \
  --num_questions $num_questions \
  --vlm_model_name $vlm_model_name \
  --max_steps_per_question 3 \
  --num_beams 2 \
  --num_top_candidates 18 \
  --max_inference_batch_size 1 \
  --num_frames 21 \
  --frame_interval 3 \
  --sampling_interval_angle 3 \
  --sampling_interval_meter 0.25 \
  --max_tries_gpt 5 \
  --num_question_chunks $num_question_chunks \
  --question_chunk_idx $chunk_id \
  --gpu $gpu_id"

echo "Running command: $cmd"
eval "$cmd"
