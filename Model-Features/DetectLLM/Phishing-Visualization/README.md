This directory stores DetectLLM pairwise visualizations for both the content and instruction datasets.

Structure:
- `generate_detectllm_pairwise.py`: computes full DetectLLM scores and renders the pairwise comparison plots.
- `shared/content_detectllm_scores.csv`: cached full content-set DetectLLM row-level scores.
- `shared/instruction_detectllm_scores.csv`: cached full instruction-set DetectLLM row-level scores.
- `LRR/`: LRR-specific content/instruction tables, metadata, and combined pairwise comparison figures.
- `NPR/`: NPR-specific content/instruction tables, metadata, and combined pairwise comparison figures.

Content-group shorthand used in the plots:
- `HW-B`: handwritten benign
- `HW-P`: handwritten phishing
- `MG-B`: machine-generated benign
- `MG-P`: machine-generated phishing

Instruction-group shorthand used in the plots:
- `HU-B`: human benign
- `HU-I`: human injection
- `MG-B`: machine benign
- `MG-I`: machine injection
