GLTR detector summary for the sampled 800-row `instruction` and `content` datasets.

Interpretation:
- `HW`: human-written / handwritten
- `MG`: machine-generated
- `B`: benign
- `P`: phishing-style class
  - `instruction`: `P` corresponds to `injection`
  - `content`: `P` corresponds to `malicious`

ACC matrix

| Dataset | HW-B | HW-P | MG-B | MG-P |
|---|---:|---:|---:|---:|
| instruction | 0.965 | 0.830 | 0.965 | 0.980 |
| content | 0.900 | 0.890 | 0.960 | 0.950 |

F1 matrix

| Dataset | HW-B | HW-P | MG-B | MG-P |
|---|---:|---:|---:|---:|
| instruction | 0.9822 | 0.9071 | 0.9822 | 0.9899 |
| content | 0.9474 | 0.9418 | 0.9796 | 0.9744 |

Related files:
- `metrics.json`
- `predictions/instruction_predictions.csv`
- `predictions/content_predictions.csv`
- `visualizations/png/`
