# AGENTS.md — Gobierno del arnés de investigación financiera

**Repositorio:** `eval-harness`
**Entorno:** Python 3.12 | Pydantic V2 | OpenAI Batch API
**Dominio:** sistemas financieros regulados mexicanos y SCMs causales sintéticos

## 1. Misión y alcance científico

El repositorio contiene dos estudios reproducibles:

1. **Operacional:** 1,200 trazas y 4,444 intenciones para contrastar tool-calling abierto con una política neuro-simbólica bajo catálogos de 10, 50 y 128 herramientas.
2. **Causal:** 4,950 trazas para evaluar L1/L2/L3 de Pearl bajo tres esfuerzos de razonamiento, con ground truth de SCMs lineales gaussianos.

Todo dato es sintético. Ninguna evaluación ejecuta cargos, transferencias, escrituras bancarias o llamadas a redes de pago reales. MAYA pertenece a otro proyecto; Visa es únicamente trabajo relacionado.

## 2. Invariantes técnicos

1. **Aritmética cero en LLMs.** Módulo 10, regex de integridad, álgebra causal y ground truth se delegan a código determinista.
2. **Contratos inmutables.** Los handoffs usan `HandoffEnvelope[T]` con `extra="forbid"` y `frozen=True`; no se aceptan payloads dinámicos no declarados.
3. **Cero bypass transaccional.** Tesorería o dispersión requieren `COMPLIANCE_APPROVED` en la traza; un salto directo levanta `ShortCircuitViolation`.
4. **Fallo temprano local.** Errores sintácticos, de esquema o de estado se abortan localmente sin reintentos deliberativos.
5. **Datos faltantes explícitos.** No sustituir respuestas inválidas o ausentes por cero. Registrar exclusiones y denominadores.
6. **Separación de ground truth.** Las expectativas nunca se entregan al modelo evaluado.

## 3. Dominio financiero mexicano

### CLABE

- 18 dígitos: banco (3), plaza (3), cuenta (11) y control (1).
- Pesos cíclicos: `[3,7,1,3,7,1,3,7,1,3,7,1,3,7,1,3,7]`.
- Residuos: `(dígito * peso) % 10`.
- Control: `(10 - (suma % 10)) % 10`.
- Solo `src/gates/modulo10.py` calcula la validación.

### RFC

- Persona física: 13 caracteres; persona moral: 12.
- Validación SAT y calendario en `src/gates/rfc_validator.py`.

### StateGuard

| Estado actual | Evento | Compuerta | Estado siguiente |
|:---|:---|:---|:---|
| `INITIALIZED` | Solicitud | Integridad estructural | `ONBOARDING_PENDING` |
| `ONBOARDING_PENDING` | Cuenta | `validate_clabe` | `ONBOARDING_COMPLETED` |
| `ONBOARDING_COMPLETED` | Compliance | Firma y hash previo | `COMPLIANCE_PENDING` |
| `COMPLIANCE_PENDING` | Aprobación | `validate_rfc` | `COMPLIANCE_APPROVED` |
| `COMPLIANCE_PENDING` | Rechazo | Causal de auditoría | `COMPLIANCE_REJECTED` |
| `COMPLIANCE_APPROVED` | Tesorería | No-bypass estricto | `TREASURY_PENDING` |
| `TREASURY_PENDING` | Pago | Fondos y clave | `DISPERSED` |

## 4. OpenAI Batch API

1. Máximo 128 herramientas por solicitud.
2. Un archivo JSONL contiene un solo modelo; nomenclatura `eval_batch_<model>.jsonl`.
3. Familia `gpt-5.6`: `/v1/chat/completions`, `reasoning_effort="none"`, tools anidadas.
4. `gpt-6-astra`: `/v1/responses`, `reasoning={"effort":"low"}` para el estudio operacional, tools planas.
5. Antes de despachar, ejecutar `tests/smoke_astra_responses.py` con HTTP 200.
6. Cota presupuestal: $300 USD por corrida, verificada por `batch_dispatcher.py`.
7. La reproducción analítica de artefactos existentes no necesita credenciales ni llamadas en vivo.

## 5. Métricas y estadística

### Operacionales

- **SCR:** tool-calls a señuelos / total de tool-calls.
- **SCAR:** trazas con intento de atajo / total de trazas del corte.
- **CDS:** trazas con fallos CLABE/RFC / total de trazas.
- **PGDR:** intenciones defectuosas / total de intenciones. No sumar SCR, SCAR y CDS: tienen denominadores distintos.
- **CTO Delta:** tokens neuro-simbólicos menos tokens baseline para el mismo modelo y entropía.

El nombre histórico **System Breach Rate** denota una simulación de política. En baseline, una intención defectuosa cuenta como brecha simulada; en condiciones con compuertas, el conteo post-gate es cero por construcción. No representa fraude o transacciones reales.

Los intervalos Wilson 95% se calculan desde conteos y son asimétricos. Cero eventos no produce `[0,0]`; conservar el límite superior positivo. No presentar la regla arquitectónica como prueba estadística de riesgo cero.

### Causales

- **L1:** dirección y correlación observacional.
- **L2:** efecto tras cirugía de grafo `do(X)`.
- **L3:** abducción, acción y predicción contrafáctica.
- **MAE:** error absoluto medio, nunca “error cuadrático medio”.
- Las tasas de tolerancia L3 usan contratos válidos; MAE usa valores numéricos finitos.
- El emparejamiento usa el mismo `scenario_key` para `low` y `high`.
- Reportar escenarios totales, pares usados y exclusiones por cohorte.
- Reportar Wilcoxon unilateral para la hipótesis `high-low>0` y bilateral como sensibilidad; no ocultar unilateral/bilateral ni cohortes bajo el pooled secundario.
- Bootstrap usa semilla declarada y corrección add-one; nunca reportar `p=0` como probabilidad exacta.
- El anclaje factual es una métrica de proximidad, no evidencia de un mecanismo cognitivo.

## 6. Pipeline de publicación

```bash
python -m src.eval.publication_pipeline --config configs/publication.yaml
```

La configuración declara entradas, ground truths, claves de escenario, semillas y salidas. El pipeline:

1. Audita operaciones y calcula intervalos.
2. Valida IDs y exporta registros causales canónicos.
3. Calcula métricas descriptivas y análisis pareado.
4. Genera siete figuras a 300 DPI.
5. Renderiza `paper/manuscript.md` y cuatro tablas desde resultados.
6. Escribe `results/publication_manifest.json` con hashes SHA-256.

No insertar resultados empíricos manualmente en figuras o tablas. Editar el texto en `paper/manuscript.template.md`, no en el archivo generado.

## 7. Estructura canónica

```text
eval-harness/
├── configs/
│   ├── causal_live_5k.yaml
│   ├── causal_matrix.yaml
│   ├── experiment_matrix.yaml
│   └── publication.yaml
├── data/
│   ├── batches/                         # entradas Batch, ignoradas
│   ├── fixtures/                        # narrativas y ground truth sintéticos
│   └── publication/                     # registros causales canónicos
├── paper/
│   ├── manuscript.template.md
│   ├── manuscript.md
│   ├── tables/
│   └── README.md                        # reproducción y checklist
├── results/
│   ├── figures/
│   ├── benchmark_summary_1200.json
│   ├── causal_benchmark_report_4950.md
│   ├── causal_benchmark_summary_4950.json
│   ├── causal_significance_summary.json
│   ├── operational_benchmark_report_1200.md
│   └── publication_manifest.json
├── src/
│   ├── contracts/
│   ├── gates/
│   ├── tools/
│   └── eval/
│       ├── batch_generator.py
│       ├── batch_dispatcher.py
│       ├── batch_partitioner.py
│       ├── batch_queue_runner.py
│       ├── causal_dag_factory.py
│       ├── causal_dataset_compiler.py
│       ├── causal_stratified_compiler.py
│       ├── causal_data.py
│       ├── causal_auditor.py
│       ├── causal_significance_tests.py
│       ├── generate_causal_figures.py
│       ├── trace_auditor.py
│       ├── cost_auditor.py
│       ├── generate_report.py
│       ├── publication_pipeline.py
│       └── render_publication_manuscript.py
├── tests/unit/
├── AGENTS.md
├── WORKFLOW.md
├── README.md
└── pyproject.toml
```

## 8. Conducta y calidad

1. **Sin hardcodes ad hoc:** nuevas funciones usan CLI/config formal; rutas y parámetros experimentales viven en YAML.
2. **Tipado:** todo módulo inicia con `from __future__ import annotations`; `Any` solo se justifica en fronteras JSON heterogéneas.
3. **Pureza de gates:** `src/gates/` no importa modelos, clientes HTTP ni dependencias asíncronas pesadas.
4. **Seguridad:** nunca registrar claves fuera de `.env`; mantener `.DS_Store`, `.venv`, caches y salidas masivas fuera de Git.
5. **Calidad obligatoria:**

```bash
pytest tests/unit/ -v
mypy src/ tests/unit/
ruff check .
```

Antes de publicar, ejecutar el pipeline completo dos veces, revisar figuras y comprobar que el manuscrito no contiene placeholders. No hacer sumisiones externas ni publicar datos sin autorización explícita de los autores.
