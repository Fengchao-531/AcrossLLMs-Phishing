This folder analyzes the 800-row GLTR datasets from the perspective of observed-token probabilities.

What is computed
- `gold probability`: the softmax probability GPT-2 assigns to the actual observed next token
- row-level metrics: per-row mean/median/percentile probability summaries
- token-level metrics: pooled token summaries
- combined subgroup summaries:
  - content: `human__benign`, `human__phishing`, `machine__benign`, `machine__phishing`
  - instruction: `human__benign`, `human__injection`, `machine__benign`, `machine__injection`
- subgroup plots:
  - `Results/plots/content_group_probability_distributions.png`
  - `Results/plots/instruction_group_probability_distributions.png`

Main files
- `analyze_probability_distribution.py`: extracts probabilities and writes subgroup CSV summaries
- `run_probability_distribution.sh`: simple runner

Outputs
- `Results/plots/content_group_probability_distributions.png`
- `Results/plots/instruction_group_probability_distributions.png`
- `Results/summaries/content_combined_group_summary.csv`
- `Results/summaries/content_token_group_summary.csv`
- `Results/summaries/instruction_combined_group_summary.csv`
- `Results/summaries/instruction_token_group_summary.csv`
- `Results/token_samples/*.csv`: sampled token-level rows for quick inspection
