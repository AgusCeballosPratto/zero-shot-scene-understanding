# Comprensión visual de escenas sin entrenamiento (zero-shot)

[![tests](https://github.com/AgusCeballosPratto/zero-shot-scene-understanding/actions/workflows/tests.yml/badge.svg)](https://github.com/AgusCeballosPratto/zero-shot-scene-understanding/actions/workflows/tests.yml)
![Python](<https://img.shields.io/badge/python-3.10%20%7C%203.11-blue>)
![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green)

[English](README.md) · **Español**

Un pipeline de punta a punta que convierte **cualquier imagen en una descripción estructurada y
consultable de la escena** (SceneJSON) y responde preguntas en lenguaje natural sobre ella, **sin
entrenar ningún modelo y sin mirar nunca las anotaciones al predecir**.

* **Detección de vocabulario abierto**: OWLv2 y YOLO-Worldv2 combinados por consenso, sobre un
  vocabulario LVIS de 120 categorías.
* **Segmentación de instancias**: SAM2, usando como prompt las cajas del detector.
* **Grafo de escena**: geometría, posición, tamaño y color de cada objeto, derivados de las
  máscaras, más relaciones espaciales.
* **Preguntas y respuestas fundamentadas**: un motor de reglas determinista y una capa con LLM
  (Qwen2.5-1.5B) que solo *interpreta* la pregunta. El LLM nunca calcula una respuesta.

Trabajo Práctico Integrador de la materia Inteligencia Artificial de la UTN FRC (Primavera 2026,
competencia en Kaggle). **Nota final: 10.**

📄 El [reporte técnico completo](docs/REPORTE_TECNICO.md) está en español.

![Barrido de umbral, oráculo SAM2 y experimentos](docs/figures/fig4_threshold_oracle_ablations.png)

## Resultados

Todas las métricas siguen las reglas de evaluación federada de LVIS (IoU ≥ 0,5) y se reportan
sobre un **hold-out de 40 imágenes** que nunca se usó para elegir parámetros. La selección se hizo
sobre otro grupo de 80 imágenes de *tuning*, con semilla 42.

| Componente            | Métrica                                                     | Valor                           |
| --------------------- | ------------------------------------------------------------ | ------------------------------- |
| Detección            | F1 de cajas / Precisión / Recall                            | **0,684** / 0,740 / 0,635 |
| Segmentación         | F1 de máscaras (pipeline real)                              | **0,651**                 |
| Segmentación         | F1 de máscaras con cajas perfectas (oráculo)               | 0,923                           |
| SceneJSON             | Válidos contra el schema / 100 % coherentes                 | 180/180 · 180/180              |
| Propiedades derivadas | Posición / tamaño correctos vs. máscara anotada           | 0,988 / 0,981                   |
| QA determinista       | Exactitud (preguntas con respuesta única)                   | 0,85                            |
| QA con LLM            | JSON válidos / interpretación correcta tras la validación | 100 % / 100 %                   |
| QA con LLM            | Exactitud de punta a punta / descripciones con alucinaciones | 0,85 / 0 %                      |
| Kaggle                | Puntaje público (PipelineScore)                             | 0,6817                          |

**Hallazgo principal.** Con cajas perfectas, SAM2 llega a un F1 de máscaras de 0,923; con las
cajas de nuestro detector, a 0,651. Cuando el objeto se encuentra, la silueta es igual de buena
(IoU medio 0,834 vs. 0,818). Casi toda la pérdida viene de la detección, por eso los experimentos
se concentraron en el detector.

## Cómo funciona

```mermaid
flowchart LR
    IMG[Imagen] --> OWL["OWLv2 · 4 plantillas + sinónimos"]
    IMG --> YW["YOLO-Worldv2 · TTA"]
    OWL --> CONS["Consenso + puentes LVIS + NMS"]
    YW --> CONS
    CONS -->|cajas como prompt| SAM[SAM2]
    SAM --> SCENE["SceneJSON: objetos, propiedades, relaciones"]
    Q["Texto de la pregunta"] --> LLM["LLM → Query JSON (validado)"]
    LLM --> ENGINE[Motor de reglas]
    SCENE --> ENGINE
    ENGINE --> A[Respuesta + evidencia]
```

1. **Dos detectores combinados por consenso.** OWLv2 (ViT) evalúa 4 plantillas de prompt y 12
   sinónimos visuales para nombres LVIS poco naturales (`television set` → `tv`), todo en una sola
   pasada. YOLO-World (CNN) corre sobre el mismo vocabulario. Cuando los dos ven el mismo objeto se
   combinan los puntajes; si lo ve uno solo, tiene que superar un umbral más exigente que depende
   del tamaño y de la categoría. Completan el paso los puentes semánticos de LVIS (manija ↔ pomo,
   guante de béisbol → guante, …) y un NMS que respeta objetos apilados (libros, platos, sillas).
   El consenso por sí solo suma **+0,049 de F1** frente a OWLv2 solo.
2. **Segmentación con SAM2.** Una máscara por caja detectada, recortada a la caja, limpia de
   fragmentos y sin duplicados cuando dos detecciones reclaman el mismo objeto. La caja final
   combina 70 % detector y 30 % máscara.
3. **SceneJSON.** De cada máscara se derivan el área, el centroide, la posición en una grilla 3×3,
   el tamaño y el color dominante (k-means en CIELAB). Las relaciones espaciales (`left_of`,
   `above`, `overlaps`, …) usan un cupo de pares que reserva lugar para los pares separados, así
   las escenas densas siguen teniendo relaciones de dirección. Cada campo indica si es *observado*
   o *derivado*.
4. **Preguntas a través de un `Query` intermedio común.** Los dos modos traducen la pregunta al
   mismo JSON y lo ejecuta el mismo motor de reglas.
   * **Modo determinista:** usa los campos estructurados de la consigna.
   * **Modo con LLM:** recibe *solo* el texto de la pregunta. Su JSON se valida contra ese texto y
     se corrige cuando lo contradice.
   * **Política común:** el motor responde `unsupported` antes que inventar. El LLM solo puede
     redactar una respuesta que ya se calculó, y esa frase se descarta si no menciona el valor
     calculado.

### Experimentos (hold-out, un cambio por vez)

| Variante vs. elegido                         | F1 variante | F1 elegido | Δ       |
| -------------------------------------------- | ----------- | ---------- | -------- |
| Solo OWLv2 (sin consenso con YOLO-World)     | 0,6350      | 0,6837     | −0,0486 |
| Umbral por categoría (vs. global 0,22)      | 0,6319      | 0,6837     | −0,0517 |
| Umbral por tamaño × frecuencia             | 0,6822      | 0,6837     | −0,0015 |
| 1 plantilla de prompt (vs. 4)                | 0,6809      | 0,6837     | −0,0028 |
| SAM2 Hiera small (vs. base+) · F1 máscaras | 0,6429      | 0,6512     | −0,0083 |
| Sin limpieza de máscaras · F1 máscaras    | 0,6502      | 0,6512     | −0,0010 |

Un aprendizaje: el umbral por grupos mejoraba en desarrollo, pero **bajó** el puntaje público de
Kaggle (0,6817 → 0,6609), porque su calibración dependía de la mezcla de categorías de las
imágenes de desarrollo. Ver [`experiments/`](experiments/README.md).

## Uso rápido

```bash
git clone https://github.com/AgusCeballosPratto/zero-shot-scene-understanding.git
cd zero-shot-scene-understanding
pip install -e ".[models]"        # torch, transformers, ultralytics, sam2 (GPU recomendada)
# pip install -e ".[dev]"         # liviano: tests, motor de QA y evaluación
```

Los datos de la competencia (imágenes, anotaciones, vocabulario) no se redistribuyen. Se descargan
desde la
[competencia de Kaggle](https://www.kaggle.com/competitions/tpi-ia-2026-primavera-comprension-visual-de-escenas).

```bash
# Imagen(es) -> SceneJSON
scene-understanding predict foto.jpg --categories ruta/a/categories.csv --out escenas/ --pretty

# Preguntar sobre una escena (modo LLM)
scene-understanding ask escenas/foto.json "¿Cuántas personas hay en la imagen?" --categories ruta/a/categories.csv

# Reproducir el submission completo de Kaggle (80 SceneJSON + respuestas en los dos modos)
scene-understanding submit --data-dir /kaggle/input/<competencia> --out submission.csv

# Métricas en hold-out (+ oráculo de SAM2 con cajas anotadas)
scene-understanding evaluate --data-dir /kaggle/input/<competencia> --oracle
```

## Tests y reproducibilidad

```bash
pip install -e ".[dev]" && pytest
```

El paquete es una reorganización del notebook aprobado, y los tests verifican que no se cambió nada
en el camino:

* **Equivalencia con el notebook original.** `tests/notebook_reference.py` extrae cada función del
  `.ipynb` aprobado, y cada función migrada se compara contra ella con miles de entradas
  aleatorias. Esto cubre el consenso, el NMS, el posprocesado de SAM2, las relaciones, el motor de
  QA y la capa del LLM (con un modelo simulado que devuelve lo mismo a los dos lados).
* **Equivalencia con la salida entregada.** Escenas tomadas del `submission.csv` entregado se usan
  como fixtures. A partir de ellas, los tests recalculan las relaciones, la geometría y **las 120
  respuestas del benchmark**, y obtienen exactamente los mismos valores.
* **Verificados por mutación.** Cambiar una sola constante del consenso o del motor de QA (aunque
  sea en 0,001) hace fallar la suite.
* **Reglas de diseño como tests.** Ningún módulo de inferencia puede importar el paquete de
  evaluación ni mencionar campos de las anotaciones, y la firma, el código y el prompt real del LLM
  contienen solo el texto de la pregunta.
* **De punta a punta.** [`notebooks/verify_refactor.ipynb`](notebooks/verify_refactor.ipynb) corre
  el paquete en Kaggle y compara el submission regenerado contra el aprobado.

## Limitaciones y trabajo futuro

* Los objetos chicos y frecuentes concentran la mayoría de los perdidos (recall: chicos 0,59,
  medianos 0,73, grandes 0,92). Una segunda pasada de OWLv2 a mayor resolución requiere interpolar
  sus *position embeddings*.
* Validar los umbrales con varias particiones (*k-fold*) habría anticipado la caída del
  Experimento 7 sin depender del leaderboard.
* Una ida y vuelta entre detector y SAM2 podría corregir cajas que agrupan dos objetos o cubren uno
  solo en parte (`chair`, `curtain`, `broccoli`).

## Autores

Grupo 23 (5K2), Inteligencia Artificial, Universidad Tecnológica Nacional, Facultad Regional
Córdoba.

| Integrante                               | Legajo |
| ---------------------------------------- | ------ |
| **Agustín José Ceballos Pratto** | 93203  |
| Alan Yair Ghibaudo                       | 97570  |
| Sebastián Sidorowicz                    | 90750  |
| Genaro Agustín Villegas                 | 91541  |

## Licencia

[MIT](LICENSE). Los datos de la competencia pertenecen a sus dueños y no se incluyen.
