# eval-harness — Investigación en agentes financieros y razonamiento causal

Arnés de evaluación con datos sintéticos para estudiar dos límites complementarios de los LLMs en contextos financieros regulados:

1. **Ejecución operacional:** colisiones de herramientas, intentos de atajo, degradación de contratos y contención neuro-simbólica.
2. **Razonamiento causal:** niveles observacional, intervencional y contrafáctico de Pearl bajo distintos esfuerzos de razonamiento.

El repositorio contiene un manuscrito venue-neutral y un pipeline para regenerar todos los resultados, tablas y figuras. No ejecuta operaciones bancarias reales.

## Snapshot científico actual

### Estudio operacional

- **1,200 trazas** y **4,444 intenciones** de herramientas.
- Cuatro modelos, dos políticas de orquestación y catálogos de 10, 50 y 128 herramientas.
- PGDR agregado: **32.67%** de las intenciones.
- La política abierta simulada clasifica **14.74%** de las intenciones como brechas.
- La condición neuro-simbólica tiene un conteo post-gate de cero **por construcción arquitectónica**, no como evidencia de riesgo real cero.

Las métricas conservan conteos, denominadores e intervalos Wilson 95% asimétricos. PGDR se calcula directamente como intenciones defectuosas / intenciones totales; no suma tasas con denominadores distintos.

### Estudio causal

- **4,950 trazas**: 825 escenarios por metodología y tres esfuerzos por escenario.
- Seis topologías de SCMs lineales gaussianos con ground truth determinista.
- 2,360 predicciones L3 finitas en Estratificada y 2,365 en Generación Viva.
- 774 pares `low/high` utilizables por metodología; 51 exclusiones por cohorte.
- En el análisis completo de pares, `high` incrementa el MAE contrafáctico **19.50%** en Estratificada y **29.32%** en Generación Viva.
- Wilcoxon bilateral: `p=0.0167` en Estratificada y `p=0.0013` en Generación Viva. El análisis combinado es secundario y no sustituye el resultado por cohorte.

MAE significa **error absoluto medio**. Los valores faltantes no se sustituyen por cero.

## Manuscrito y artefactos

- [`paper/manuscript.md`](paper/manuscript.md): manuscrito generado en inglés.
- [`paper/manuscript.template.md`](paper/manuscript.template.md): fuente editable.
- [`paper/tables/`](paper/tables/): tablas renderizadas desde resultados.
- [`paper/README.md`](paper/README.md): reproducción y checklist de publicación.
- [`results/publication_manifest.json`](results/publication_manifest.json): conteos y hashes SHA-256 de entradas/salidas.

## Reproducción completa

### Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Generar resultados, figuras, tablas y manuscrito

```bash
python -m src.eval.publication_pipeline --config configs/publication.yaml
```

La configuración declara todas las rutas, patrones de entrada, campos de emparejamiento, semillas y parámetros estadísticos. El análisis existente no requiere credenciales ni nuevas llamadas a modelos.

Para omitir figuras durante una comprobación rápida:

```bash
python -m src.eval.publication_pipeline \
  --config configs/publication.yaml \
  --skip-figures
```

## Estructura principal

```text
eval-harness/
├── configs/
│   ├── experiment_matrix.yaml
│   ├── causal_matrix.yaml
│   ├── causal_live_5k.yaml
│   └── publication.yaml          # pipeline científico completo
├── data/
│   ├── batches/                  # entradas Batch API, ignoradas
│   ├── fixtures/                 # ground truth y narrativas sintéticas
│   └── publication/              # registros causales canónicos
├── paper/                        # manuscrito, tablas y guía
├── results/
│   ├── figures/                  # siete figuras a 300 DPI
│   ├── benchmark_summary_1200.json
│   ├── causal_benchmark_summary_4950.json
│   ├── causal_significance_summary.json
│   └── publication_manifest.json
├── src/
│   ├── contracts/                # contratos financieros inmutables
│   ├── gates/                    # validaciones deterministas
│   ├── tools/                    # señuelos léxicos
│   └── eval/
│       ├── causal_data.py        # frontera canónica de registros
│       ├── causal_auditor.py     # métricas descriptivas
│       ├── causal_significance_tests.py
│       ├── publication_pipeline.py
│       └── render_publication_manuscript.py
└── tests/unit/
```

## Validación

```bash
pytest tests/unit/ -v
mypy src/ tests/unit/
ruff check .
```

La generación de nuevas trazas mediante OpenAI Batch API es opcional y queda separada de la reproducción analítica. Para ese flujo operativo, consulta [`WORKFLOW.md`](WORKFLOW.md) y las reglas de [`AGENTS.md`](AGENTS.md).

## Alcance y limitaciones

- Todos los datos son sintéticos; no hay clientes, credenciales ni movimientos reales.
- No se llama a un motor SPEI, base bancaria, emisor o red de pagos.
- El cero post-gate no representa una tasa de fraude observada ni una garantía universal.
- El snapshot causal no es una muestra aleatoria de pools sintéticos más grandes.
- Las diferencias entre metodologías narrativas son descriptivas, no efectos causales identificados.
- Visa se cita únicamente como trabajo relacionado; no hay comparación numérica ni validación cruzada.
