# Paquete de publicación

## Estado

`manuscript.md` es un borrador venue-neutral en inglés para revisión técnica. No tiene autores, afiliaciones ni venue inventados y no ha sido sometido. `manuscript.template.md` es la fuente editable; el manuscrito y las tablas se regeneran desde los resultados.

## Requisitos

- Python 3.12.
- Dependencias del proyecto: `pip install -e ".[dev]"`.
- Las trazas operacionales y causales originales disponibles en las rutas declaradas por `configs/publication.yaml`.
- Ninguna credencial es necesaria para auditar, analizar o renderizar artefactos existentes.

## Reproducción completa

Desde la raíz del repositorio:

```bash
python -m src.eval.publication_pipeline --config configs/publication.yaml
```

El pipeline ejecuta, en orden:

1. Auditoría de 1,200 trazas operacionales.
2. Validación y exportación de 4,950 registros causales canónicos.
3. Métricas descriptivas L1/L2/L3.
4. Emparejamiento `low/high`, Wilcoxon, t de Student secundaria y bootstrap.
5. Siete figuras a 300 DPI.
6. Renderizado del manuscrito y cuatro tablas.
7. Manifiesto SHA-256 de entradas y salidas.

Para validar solamente los cálculos sin regenerar figuras:

```bash
python -m src.eval.publication_pipeline \
  --config configs/publication.yaml \
  --skip-figures
```

Para renderizar únicamente el manuscrito desde resultados ya generados:

```bash
python -m src.eval.render_publication_manuscript
```

## Datos y trazabilidad

Los registros canónicos se incluyen en:

- `data/publication/causal_records_stratified.jsonl`
- `data/publication/causal_records_live_5k.jsonl`

Contienen únicamente datos sintéticos necesarios para el análisis, sin razonamiento encriptado del proveedor. Las respuestas raw de OpenAI pueden ser grandes y no se vuelven a publicar automáticamente. Sus rutas, tamaños y hashes quedan en `results/publication_manifest.json`.

Para una distribución externa, decidir conscientemente si se publican las trazas raw o únicamente los registros canónicos. No subir credenciales, `.env` ni datos fuera del alcance sintético.

## Verificación técnica

```bash
pytest tests/unit/ -v
mypy src/ tests/unit/
ruff check .
```

Además:

- Ejecutar el pipeline dos veces y comprobar que los hashes de salida no cambian.
- Revisar visualmente las siete figuras.
- Confirmar que no quedan placeholders `{{...}}` en el manuscrito.
- Contrastar los valores del texto con `results/*.json` y `paper/tables/`.

## Revisión científica antes de someter

- No describir MAE como error cuadrático.
- No confundir 1,200 trazas con 4,444 intenciones.
- No confundir 4,950 trazas causales con 1,548 pares completos.
- Reportar por separado Wilcoxon unilateral y bilateral.
- En Estratificada, el resultado bilateral no cumple `alpha=0.01`; no ocultarlo mediante el análisis combinado.
- No reportar `p=0` para bootstrap; se usa corrección add-one.
- No presentar el cero post-gate como riesgo real cero: es una cota de la política simulada.
- No atribuir a Visa, Banorte o una red de pagos validación de estos resultados.
- No afirmar muestreo aleatorio del snapshot causal ni generalizar a otros modelos.

## Antes de una sumisión real

1. Elegir venue y adaptar formato, extensión y anonimización.
2. Incorporar autores, afiliaciones, financiamiento y contribuciones reales.
3. Completar revisión humana científica y de dominio.
4. Decidir la licencia y el canal de distribución de datos y código.
5. Generar el PDF con la herramienta exigida por el venue, si corresponde.
6. Crear un tag de release únicamente después de aprobar la versión final.

La sumisión externa y cualquier publicación de datos requieren una decisión explícita de los autores; no forman parte del pipeline local.
