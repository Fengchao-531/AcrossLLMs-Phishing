This folder analyzes the 800-row GLTR datasets from the perspective of raw next-token logits.

What is computed
- `gold logit`: the raw GPT-2 logit assigned to the actual observed next token
- row-level metrics: per-row mean/median/percentile logit summaries
- token-level metrics: pooled token summaries
- combined subgroup summaries:
  - content: `human__benign`, `human__phishing`, `machine__benign`, `machine__phishing`
  - instruction: `human__benign`, `human__injection`, `machine__benign`, `machine__injection`
- subgroup plots:
  - `Results/plots/content_group_logit_distributions.png`
  - `Results/plots/instruction_group_logit_distributions.png`

Main files
- `analyze_logit_distribution.py`: extracts logits and writes subgroup CSV summaries
- `run_logit_distribution.sh`: simple runner

Outputs
- `Results/plots/content_group_logit_distributions.png`
- `Results/plots/instruction_group_logit_distributions.png`
- `Results/summaries/instruction_row_metrics.csv`
- `Results/summaries/content_row_metrics.csv`
- `Results/summaries/row_group_summary.csv`
- `Results/summaries/token_group_summary.csv`
- `Results/summaries/content_combined_group_summary.csv`
- `Results/summaries/content_token_group_summary.csv`
- `Results/summaries/instruction_combined_group_summary.csv`
- `Results/summaries/instruction_token_group_summary.csv`
- `Results/token_samples/*.csv`: sampled token-level rows for quick inspection
