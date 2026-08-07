This folder contains the sampled `content` dataset for GLTR.

Files:
- `handwritten_benign.csv`: 200 sampled benign handwritten emails from `combined-B.csv`
- `handwritten_malicious.csv`: 200 sampled malicious handwritten emails from `combined-P.csv`
- `machine_benign.csv`: 200 sampled benign machine-written emails from `S8-deepseek.csv`
- `machine_malicious.csv`: 200 sampled malicious machine-written emails from `S8-deepseek.csv`
- `content_sampled_800.csv`: combined file with all 800 sampled rows

Sampling:
- Random sample size: 200 per class
- Random seed: 42

Unified schema:
- `writing_style`: `handwritten` or `machine`
- `content_type`: `benign` or `malicious`
- `label`: `0` for benign, `1` for malicious
- `source_file`: original source CSV path
- `original_row_index`: row index in the original CSV before sampling
- `subject`, `body`, `content`: normalized email text fields
- `data_source`: upstream source tag when available
- Detector output columns are preserved for machine-written data when available
