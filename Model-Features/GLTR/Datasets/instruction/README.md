This folder contains the sampled `instruction` dataset for GLTR.

Completed files:
- `human_benign.csv`: 200 sampled benign instructions
- `human_injection.csv`: 200 sampled injection/jailbreak instructions
- `instruction_human_sampled_400.csv`: combined file with all 400 sampled human instructions

Actual source used for the completed human files:
- Requested source category: the user pointed to the Kaggle prompt-injection dataset
- Resolved accessible mirror used here: `neuralchemy/Prompt-injection-dataset` on Hugging Face
- Config used: `core`
- Reason: the Kaggle page was referenced, but direct programmatic access was not available in the current environment, while the public Hugging Face mirror exposed the schema and rows directly

Sampling:
- Random sample size: 200 per class
- Random seed: 42

Schema:
- `writing_style`: currently `human`
- `instruction_type`: `benign` or `injection`
- `label`: `0` for benign, `1` for injection
- `source_file`: source URL or file note
- `source_dataset`: dataset identifier
- `split`: original dataset split
- `original_row_index`: row index inside the original split before sampling
- `instruction`: normalized instruction text
- `text`: original raw text field
- `category`, `source`, `severity`, `group_id`, `augmented`, `tags`: upstream metadata preserved from the source dataset

Pending machine-written files:
- `wildjailbreak` was requested for machine-written adversarial benign/harmful instructions
- The official dataset page and card were verified, but the data files are gated and the current environment is not authenticated for access
- Verified official file names:
  - `train/train.tsv`
  - `eval/eval.tsv`
- Verified official prompt types:
  - `adversarial_harmful`
  - `adversarial_benign`

Download script:
- `FC-W4/Model-Features/GLTR/download_wildjailbreak.py`
- Example:
  - `python FC-W4/Model-Features/GLTR/download_wildjailbreak.py`
- The script writes:
  - raw exports to `instruction/wildjailbreak/raw/`
  - normalized adversarial instruction files to `instruction/wildjailbreak/normalized/`
  - per-model sampled files to `instruction/wildjailbreak_by_model/` when a model column exists
  - `DOWNLOAD_FAILED.txt` if Hugging Face access is not available yet

Prepared output location for the pending by-model export:
- `wildjailbreak_by_model/`

Once access is available, the planned outputs are:
- one sampled single-model dataset with 200 rows for `adversarial_benign` and 200 rows for `adversarial_harmful`
- one separate dataset per model, per class, each sampled to 200 rows when available
