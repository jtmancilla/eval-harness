# Benchmark de inferencia causal — Escalera de Pearl (L1, L2, L3)
**Modelo evaluado:** `gpt-6-astra` | **N = 4,950 trazas**

L1 evalúa dirección observacional, L2 efectos intervencionales y L3 valores contrafácticos.
MAE significa error absoluto medio. Las tasas de tolerancia L3 usan contratos válidos
como denominador; los MAE usan únicamente valores numéricos finitos disponibles.

| Metodología | Esfuerzo | Trazas | Contrato válido (%) | L1 Dir. Acc (%) | L1 MAE | L2 Dir. Acc (%) | L2 MAE | L3 válidas | L3 Acc (±0.2 SD) | L3 MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Estratificada` | `low` | 825 | 100.0% | 73.8% | 0.488 | 92.8% | 0.295 | 800 | 56.4% | 0.308 |
| `Estratificada` | `medium` | 825 | 100.0% | 73.8% | 0.550 | 93.3% | 0.271 | 764 | 55.3% | 0.310 |
| `Estratificada` | `high` | 825 | 100.0% | 73.8% | 0.579 | 93.2% | 0.295 | 796 | 54.9% | 0.370 |
| `Generación viva` | `low` | 825 | 100.0% | 73.3% | 0.470 | 90.3% | 0.162 | 802 | 64.1% | 0.191 |
| `Generación viva` | `medium` | 825 | 100.0% | 73.8% | 0.534 | 89.5% | 0.158 | 769 | 61.1% | 0.193 |
| `Generación viva` | `high` | 825 | 100.0% | 73.7% | 0.567 | 90.3% | 0.171 | 794 | 59.4% | 0.254 |

Las inferencias estadísticas y sus hipótesis se reportan por separado en
`results/causal_significance_summary.json`; este documento es descriptivo.
