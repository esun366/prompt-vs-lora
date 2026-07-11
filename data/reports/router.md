# Diagnostic router results

Labeled failures: 11  |  label4 counts: {'lora': 5, 'neither': 2, 'either': 4}

Binary target: prompt-fixable (prompt|either) vs not (lora|neither)

| configuration | accuracy | macro-F1 |
|---|---|---|
| always-prompt | 0.364 | 0.267 |
| always-lora | 0.636 | 0.389 |
| random | 0.182 | 0.154 |
| critic-judgment-only | 0.364 | 0.267 |
| paraphrase-sensitivity>=0.5 | 0.727 | 0.718 |
| logreg [behavioral] | 0.818 | 0.804 |
| tree-d2 [behavioral] | 0.909 | 0.895 |
| logreg [mechanistic] | 0.455 | 0.312 |
| tree-d2 [mechanistic] | 0.273 | 0.214 |
| logreg [behavioral+mechanistic] | 0.636 | 0.633 |
| tree-d2 [behavioral+mechanistic] | 0.727 | 0.686 |
| logreg [behavioral+mechanistic+critic] | 0.818 | 0.804 |
| tree-d2 [behavioral+mechanistic+critic] | 0.727 | 0.686 |

Class balance: prompt-fixable=4/11 (0.36); a perfect router scores 1.0 by construction.

