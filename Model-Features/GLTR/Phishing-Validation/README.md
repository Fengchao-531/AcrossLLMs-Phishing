This folder quantifies content phishing-vs-benign and instruction injection-vs-benign separability.

Method-specific pairwise phishing-vs-benign folders:
- `entropy/`: code, row-level data, summaries, and the 6-comparison figure for `mean_top10_entropy`
- `logits/`: code, row-level data, summaries, and the 6-comparison figure for `mean_gold_logit`

Datasets
- `content`: handwritten vs machine subsets, positive class = `malicious` (reported as phishing)
- `instruction`: human vs machine subsets, positive class = `injection`

Features evaluated
- `mean_gold_logit`
- `mean_gold_prob`
- `mean_log_rank`
- `mean_logit_margin`

Outputs
- `Results/tables/content_auc_summary.csv`
- `Results/tables/instruction_auc_summary.csv`
- `Results/tables/all_auc_summary.csv`
- `Results/tables/content_human_auc.csv`
- `Results/tables/content_machine_auc.csv`
- `Results/tables/instruction_human_auc.csv`
- `Results/tables/instruction_machine_auc.csv`
- `Results/tables/content_feature_rows.csv`
- `Results/tables/instruction_feature_rows.csv`
- `Results/plots/content_human_feature_distributions.png`
- `Results/plots/content_machine_feature_distributions.png`
- `Results/plots/instruction_human_feature_distributions.png`
- `Results/plots/instruction_machine_feature_distributions.png`
- `Results/plots/content_roc_curves.png`
- `Results/plots/instruction_roc_curves.png`
