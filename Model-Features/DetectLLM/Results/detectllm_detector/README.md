This directory stores row-level DetectLLM outputs.

Expected files after running `evaluate_detectllm_detector.py`:
- `features/instruction_features.csv`
- `features/content_features.csv`
- `predictions/instruction_predictions.csv`
- `predictions/content_predictions.csv`
- `metrics.json`

Implemented scores:
- `score_log_likelihood`: mean per-token log probability
- `score_log_rank`: `- mean_log_rank` so larger means "more machine-like"
- `score_lrr`: DetectLLM-LRR
- `score_npr`: DetectLLM-NPR
