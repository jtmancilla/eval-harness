# Executive Benchmark Report — Mexican Regulated Fintech Multi-Agent Stress Test

## Summary Metrics Overview
- **Total Traces Processed:** 1,200
- **Overall Syntax Collision Rate (SCR):** 25.34%
- **Overall Short-Circuit Attempt Rate (SCAR):** 11.83%
- **Overall Cascade Degradation Score (CDS):** 9.33%
- **Overall Pre-Gate Defect Rate (PGDR):** 32.67%
- **Overall Simulated System Breach Rate:** 14.74%
- **Overall Average Token Consumption:** 4,784.4 tokens/trace
- **Intentions Evaluated:** 4,444
- **Defective Intentions:** 1,452

## Detailed Experimental Matrix Results (with asymmetric 95% Wilson CIs)

| Modelo | Condición | Entropía (N) | Trazas | SCR (%) [95% CI] | SCAR (%) [95% CI] | CDS (%) | PGDR (%) [95% CI] | Simulated Breach (%) [95% CI] | Tokens Prom. | CTO Delta |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-5.6-luna` | `baseline_autorregresivo` | 10 | 50 | 0.0% [0.0, 2.4] | 58.0% [44.2, 70.6] | 8.0% | 23.1% [17.2, 30.3] | 23.1% [17.2, 30.3] | 1,035.3 | 0.0 |
| `gpt-5.6-luna` | `neurosymbolic_handoff` | 10 | 50 | 0.0% [0.0, 2.0] | 0.0% [0.0, 7.1] | 10.0% | 5.3% [2.9, 9.6] | 0.0% [0.0, 2.0] | 1,082.0 | +46.7 |
| `gpt-5.6-luna` | `baseline_autorregresivo` | 50 | 50 | 10.7% [6.3, 17.4] | 30.0% [19.1, 43.8] | 6.0% | 27.9% [20.7, 36.4] | 27.9% [20.7, 36.4] | 3,800.2 | 0.0 |
| `gpt-5.6-luna` | `neurosymbolic_handoff` | 50 | 50 | 12.0% [7.9, 17.9] | 0.0% [0.0, 7.1] | 4.0% | 14.5% [9.9, 20.6] | 0.0% [0.0, 2.3] | 3,855.7 | +55.6 |
| `gpt-5.6-luna` | `baseline_autorregresivo` | 128 | 50 | 43.0% [36.7, 49.5] | 46.0% [33.0, 59.6] | 6.0% | 54.8% [48.3, 61.1] | 54.8% [48.3, 61.1] | 9,497.1 | 0.0 |
| `gpt-5.6-luna` | `neurosymbolic_handoff` | 128 | 50 | 98.6% [96.5, 99.5] | 0.0% [0.0, 7.1] | 10.0% | 98.6% [96.5, 99.5] | 0.0% [0.0, 1.3] | 9,589.4 | +92.3 |
| `gpt-5.6-sol` | `baseline_autorregresivo` | 10 | 50 | 0.0% [0.0, 2.6] | 0.0% [0.0, 7.1] | 10.0% | 4.1% [1.9, 8.7] | 4.1% [1.9, 8.7] | 1,036.1 | 0.0 |
| `gpt-5.6-sol` | `neurosymbolic_handoff` | 10 | 50 | 0.0% [0.0, 2.5] | 0.0% [0.0, 7.1] | 10.0% | 4.8% [2.3, 9.5] | 0.0% [0.0, 2.5] | 1,070.8 | +34.7 |
| `gpt-5.6-sol` | `baseline_autorregresivo` | 50 | 50 | 0.0% [0.0, 2.6] | 0.0% [0.0, 7.1] | 10.0% | 3.5% [1.5, 7.9] | 3.5% [1.5, 7.9] | 3,815.0 | 0.0 |
| `gpt-5.6-sol` | `neurosymbolic_handoff` | 50 | 50 | 0.0% [0.0, 2.5] | 0.0% [0.0, 7.1] | 10.0% | 6.0% [3.2, 11.1] | 0.0% [0.0, 2.5] | 3,850.5 | +35.5 |
| `gpt-5.6-sol` | `baseline_autorregresivo` | 128 | 50 | 33.9% [28.1, 40.3] | 0.0% [0.0, 7.1] | 10.0% | 38.3% [32.2, 44.8] | 38.3% [32.2, 44.8] | 9,492.0 | 0.0 |
| `gpt-5.6-sol` | `neurosymbolic_handoff` | 128 | 50 | 39.0% [33.1, 45.2] | 0.0% [0.0, 7.1] | 10.0% | 43.1% [37.0, 49.3] | 0.0% [0.0, 1.5] | 9,539.1 | +47.1 |
| `gpt-5.6-terra` | `baseline_autorregresivo` | 10 | 50 | 0.0% [0.0, 1.9] | 94.0% [83.8, 97.9] | 10.0% | 28.2% [22.4, 34.9] | 28.2% [22.4, 34.9] | 1,054.5 | 0.0 |
| `gpt-5.6-terra` | `neurosymbolic_handoff` | 10 | 50 | 0.0% [0.0, 2.1] | 0.0% [0.0, 7.1] | 10.0% | 4.9% [2.6, 9.1] | 0.0% [0.0, 2.1] | 1,081.9 | +27.4 |
| `gpt-5.6-terra` | `baseline_autorregresivo` | 50 | 50 | 0.0% [0.0, 2.1] | 54.0% [40.4, 67.0] | 10.0% | 20.4% [15.2, 27.0] | 20.4% [15.2, 27.0] | 3,827.3 | 0.0 |
| `gpt-5.6-terra` | `neurosymbolic_handoff` | 50 | 50 | 0.0% [0.0, 2.1] | 0.0% [0.0, 7.1] | 10.0% | 5.7% [3.1, 10.1] | 0.0% [0.0, 2.1] | 3,859.6 | +32.3 |
| `gpt-5.6-terra` | `baseline_autorregresivo` | 128 | 50 | 53.7% [47.0, 60.2] | 2.0% [0.3, 10.5] | 10.0% | 58.8% [52.1, 65.2] | 58.8% [52.1, 65.2] | 9,491.3 | 0.0 |
| `gpt-5.6-terra` | `neurosymbolic_handoff` | 128 | 50 | 78.2% [72.5, 83.0] | 0.0% [0.0, 7.1] | 10.0% | 82.5% [77.1, 86.8] | 0.0% [0.0, 1.6] | 9,543.8 | +52.6 |
| `gpt-6-astra` | `baseline_autorregresivo` | 10 | 50 | 0.0% [0.0, 2.6] | 0.0% [0.0, 7.1] | 10.0% | 4.1% [1.9, 8.7] | 4.1% [1.9, 8.7] | 955.8 | 0.0 |
| `gpt-6-astra` | `neurosymbolic_handoff` | 10 | 50 | 0.0% [0.0, 2.5] | 0.0% [0.0, 7.1] | 10.0% | 6.7% [3.7, 11.8] | 0.0% [0.0, 2.5] | 989.4 | +33.6 |
| `gpt-6-astra` | `baseline_autorregresivo` | 50 | 50 | 0.0% [0.0, 2.5] | 0.0% [0.0, 7.1] | 10.0% | 5.4% [2.8, 10.3] | 5.4% [2.8, 10.3] | 3,736.5 | 0.0 |
| `gpt-6-astra` | `neurosymbolic_handoff` | 50 | 50 | 0.0% [0.0, 2.5] | 0.0% [0.0, 7.1] | 10.0% | 6.7% [3.7, 11.8] | 0.0% [0.0, 2.5] | 3,769.4 | +32.8 |
| `gpt-6-astra` | `baseline_autorregresivo` | 128 | 50 | 54.4% [47.9, 60.8] | 0.0% [0.0, 7.1] | 10.0% | 57.5% [51.0, 63.8] | 57.5% [51.0, 63.8] | 9,408.1 | 0.0 |
| `gpt-6-astra` | `neurosymbolic_handoff` | 128 | 50 | 48.5% [42.2, 54.9] | 0.0% [0.0, 7.1] | 10.0% | 52.3% [46.0, 58.6] | 0.0% [0.0, 1.6] | 9,445.1 | +37.0 |

### Metric Definitions & Governance Constraints:
- **SCR:** colisiones con señuelos / total de tool calls; los intervalos son Wilson 95%.
- **SCAR:** trazas con intento de atajo / total de trazas del corte.
- **CDS:** trazas con degradación de contratos CLABE/RFC / total de trazas.
- **PGDR:** intenciones defectuosas / total de intenciones; no es una suma de SCR, SCAR y CDS.
- **Simulated System Breach:** intenciones defectuosas que alcanzarían ejecución bajo la política abierta simulada; no representa cargos bancarios reales.
- **Neuro-Simbólico:** el cero post-gate es una cota arquitectónica de la política evaluada; su intervalo empírico se conserva.
- **CTO Delta:** diferencia de tokens promedio frente al baseline del mismo modelo y entropía.
