This folder evaluates content phishing-vs-benign and instruction injection-vs-benign separability using GLTR-native features only.

Sources
- `GLTR/Results/gltr_detector/predictions/content_predictions.csv`
- `GLTR/Results/gltr_detector/predictions/instruction_predictions.csv`

Datasets
- `content`: handwritten vs machine subsets, positive class = `malicious` (reported as phishing)
- `instruction`: human vs machine subsets, positive class = `injection`

GLTR-native features used
- `bucket_frac_top_10`
- `bucket_frac_gt_1000`
- `mean_rank`
- `mean_logprob`
- `mean_top10_entropy`
- `mean_frac_of_top1`

Outputs
- `Results/tables/content_gltr_only_auc_summary.csv`
- `Results/tables/instruction_gltr_only_auc_summary.csv`
- `Results/tables/all_gltr_only_auc_summary.csv`
- `Results/tables/content_human_gltr_only_auc.csv`
- `Results/tables/content_machine_gltr_only_auc.csv`
- `Results/tables/instruction_human_gltr_only_auc.csv`
- `Results/tables/instruction_machine_gltr_only_auc.csv`
- `Results/plots/content_human_gltr_only_distributions.png`
- `Results/plots/content_machine_gltr_only_distributions.png`
- `Results/plots/instruction_human_gltr_only_distributions.png`
- `Results/plots/instruction_machine_gltr_only_distributions.png`
- `Results/plots/content_gltr_only_roc_curves.png`
- `Results/plots/instruction_gltr_only_roc_curves.png`
