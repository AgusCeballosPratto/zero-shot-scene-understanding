> Reporte técnico original del Trabajo Práctico Integrador, tal como fue entregado (las figuras se
> extrajeron a `docs/figures/`). Las referencias al notebook corresponden a
> `notebooks/TPI_IA_2026P_23.ipynb`; el código equivalente vive en `src/scene_understanding/`.

# Reporte Técnico — Comprensión visual de escenas

<center>

**Universidad Tecnológica Nacional — Facultad Regional Córdoba**

**Ingeniería en Sistemas de Información**

Cátedra de Inteligencia Artificial
Trabajo Práctico Integrador — Primavera 2026</center>

|                     |                              |
| ------------------- | ---------------------------- |
| **Grupo**     | 23                           |
| **Comisión** | 5K2                          |
| **Notebook**  | `TPI_IA_2026P_23` (Kaggle) |
| **Fecha**     | 1 de Noviembre de 2026       |

| Integrante                      | Legajo |
| ------------------------------- | ------ |
| Ceballos Pratto, Agustín José | 93203  |
| Ghibaudo, Alan Yair             | 97570  |
| Sidorowicz, Sebastián          | 90750  |
| Villegas, Genaro Agustín       | 91541  |

---

## Índice

1. [Análisis del dataset (EDA)](#1-análisis-del-dataset-eda)
2. [Metodología](#2-metodología)
   2.1 Pipeline visual · 2.2 Preguntas y respuestas
3. [Resultados](#3-resultados)
   3.1 Detección · 3.2 Segmentación y oráculo SAM2 · 3.3 Representación y QA · 3.4 Experimentos
4. [Discusión y análisis de errores](#4-discusión-y-análisis-de-errores)
   4.1 Qué funcionó · 4.2 Qué no funcionó · 4.3 Dónde se equivoca el sistema
5. [Conclusiones y trabajo futuro](#5-conclusiones-y-trabajo-futuro)
6. [Anexo — Glosario](#anexo--glosario)

---

## 1. Análisis del dataset (EDA)

**Problemática:** Identificación de objetos dentro de una foto (input) basadas en las características que presenten estos objetos.

Durante el desarrollo del trabajo práctico contamos con 120 imágenes anotadas con LVIS (cada objeto tiene su categoría, su caja y su silueta), un vocabulario fijo de 120 categorías y 60 preguntas de ejemplo sobre 20 de esas imágenes.

El test de Kaggle son otras 60 imágenes sin anotaciones públicas. Las anotaciones solo se leyeron para analizar y para medir, en celdas marcadas `[EDA]` y `[EVAL]` dentro del Notebook, el pipeline que genera las respuestas nunca las ve.

* Un chequeo automático del notebook revisa el código de todas las funciones del pipeline (detector, SAM2 y su limpieza, propiedades, escena y preguntas) y falla si alguna menciona las anotaciones.

**Tabla 1 — Resumen del conjunto de desarrollo**

| Aspecto                                | Valor                                                                                                            |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Imágenes (dev / test)                 | 120 / 60                                                                                                         |
| Categorías del vocabulario            | 120 (todas aparecen al menos una vez en desarrollo)                                                              |
| Objetos anotados                       | 1.790                                                                                                            |
| Objetos por imagen                     | media: 14,9 - mediana: 10 - mín: 5 - máx: 66 - p90: 27                                                         |
| Ancho / alto (px)                      | 224–640 / 332–640 (51 resoluciones distintas)                                                                  |
| Proporción ancho/alto                 | 0,45–1,78 (mediana 1,33 ≈ 4:3)                                                                                 |
| Tamaño típico de un objeto (mediana) | 0,29 % del área de la imagen                                                                                    |
| Tamaños (umbral 1 % / 10 % del área) | chicos 71,1 % · medianos 24,0 % · grandes 4,9 %                                                                |
| Preguntas del benchmark                | 60: descripción 20, conteo 10, existencia 10, relación 10, posición 5, tamaño 5 (50 categorías mencionadas) |

![Figura 1 — EDA: dimensiones, top categorías, tamaño relativo y estado de los pares LVIS](figures/fig1_eda.png)

*Figura 1. Resoluciones de las imágenes, las 18 categorías con más objetos, distribución del tamaño relativo de los objetos (escala logarítmica) y estado de los 14.400 pares imagen-categoría.*

El análisis nos dejó cinco conclusiones, en donde cada una llevó a tomar una decisión concreta.

**1. Pocas categorías se llevan la mayoría de los objetos ("cola larga"):**  34 de las 120 categorías (28 %) concentran la mitad de los objetos. Las más comunes, como *book*, *car*, *chair*, *box* y *wheel*, son cosas que aparecen repetidas y amontonadas en la misma foto.
**Decisión:** No observamos el F1 global, también observamos como actúa el detector cuando se enfrenta a una categoría frecuente, común o rara. Además, para algunas categorías agregamos sinónimos en el texto que recibe el detector, porque su nombre en LVIS es poco natural (por ejemplo, *television set* en lugar de *tv*).

**2. LVIS no sabe la respuesta para la gran mayoría de los casos (93,9 %):**
LVIS no revisó todas las categorías en todas las imágenes. Para cada imagen sabe tres cosas:

* Qué categorías están (y dónde).
* Cuáles verificó que **no** están.
* Del resto no sabe nada.

De los 14.400 pares imagen-categoría posibles (120 × 120), solo 764 son positivos, 118 son negativos verificados y 13.518 (93,9 %) quedan sin verificar.

Por ejemplo: Si predecimos "silla" en una imagen donde nadie revisó si había sillas, no hay forma de saber si acertamos, así que esa predicción **no se cuenta ni como acierto ni como error: se ignora**.

**Decisión:** Implementamos un evaluador propio, basado en las reglas del enunciado, con el cual siempre reportamos la **cobertura** (porcentaje de predicciones efectuadas por nosotros que LVIS sí sabe evaluar).

Una precisión alta con cobertura baja dice poco, porque se calculó sobre una porción chica de lo que predijimos. Nuestro evaluador fue validado con el ejemplo del enunciado y con una prueba de control: si le pasamos como predicción las propias anotaciones, da F1 = 1,0.

**3. Los objetos de una misma clase casi no se pisan entre sí:** Medimos cuánto se superponen las cajas anotadas (con IoU, ver glosario).

* Entre objetos de la misma clase, solo 19 de 445 pares superan IoU 0,5;
* Entre clases distintas hay 42 pares, que son oclusiones reales (por ejemplo, una persona delante de una silla).

**Decisión:** Utilizamos un NMS por clase con IoU 0,5 para borrar detecciones duplicadas de un mismo objeto (con ese umbral casi nunca borraríamos un objeto real), y no aplicarlo entre clases distintas, para no eliminar objetos que de verdad están uno delante del otro.

**4. Los objetos son chicos:** El 71,1 % ocupa menos del 1 % de la imagen y casi ninguna imagen supera los 640 px de lado.

**Decisión:** Mantenemos los umbrales de tamaño entre 1 % y 10 % (son fáciles de interpretar y reflejan cómo es el dataset) y analizamos los aciertos por tamaño. Además, como OWLv2 agranda internamente cada imagen a 960 px, nos quedó la pregunta de si convendría procesarla a su tamaño real de 640 px (Experimento 1).

**5. Los fotógrafos centran el sujeto:** Si los objetos estuvieran repartidos al azar, cada casilla de una grilla 3×3 tendría un 11,1 % y la casilla central tiene el 19,2 %.

**Decisión:** El cálculo de la posición es definido por el schema y no se toca, pero si el sistema responde "center" seguido, eso no indica un bug: es como son las fotos.

---

## 2. Metodología

### 2.1 Pipeline visual

El pipeline toma **cualquier imagen**, sin acceso a anotaciones, y produce un **SceneJSON**: un archivo estructurado con cada objeto, su silueta, sus propiedades y sus relaciones, validado contra el schema oficial. Funciona como una cadena de cinco etapas, donde cada una usa el resultado de la anterior.

```
 ┌──────────────┐
 │ Imagen RGB   │
 └──────┬───────┘
        ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 1. PERCEPCIÓN (detección híbrida open-vocabulary)             │
 │   OWLv2 (ViT, 960 px)            YOLO-Worldv2 (CNN, 1024 px)  │
 │   4 templates + 12 sinónimos     vocabulario + sinónimos, TTA │
 │        └──────────► Consenso ViT/CNN ◄──────────┘             │
 │        + puentes semánticos LVIS + NMS por clase (relajado    │
 │          para categorías apiladas) + umbral global 0,22       │
 └──────┬────────────────────────────────────────────────────────┘
        ▼  cajas (xywh) + score + categoría
 ┌───────────────────────────────────────────────────────────────┐
 │ 2. SEGMENTACIÓN — SAM2.1 Hiera base_plus, caja como prompt    │
 │    recorte a la caja + cierre 3×3 + filtro de fragmentos      │
 │    → RLE propio NO comprimido, column-major, inicia en 0      │
 └──────┬────────────────────────────────────────────────────────┘
        ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 3. PROPIEDADES Y RELACIONES                                   │
 │    área, area_ratio, centroide, posición 3×3, tamaño          │
 │    color dominante: K-Means (RGB) → color más cercano en Lab  │
 │    relaciones: left_of, right_of, above, below, overlaps      │
 │    (cupo de 80 pares, mitad reservada a pares separados)      │
 └──────┬────────────────────────────────────────────────────────┘
        ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 4. SceneJSON + procedencia (observado / derivado / null)      │
 │    validación de schema + chequeos de consistencia            │
 └──────┬────────────────────────────────────────────────────────┘
        ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 5. TRAZABILIDAD: JSONL por etapa (tiempos, parámetros,        │
 │    estado, artefactos, errores) + metadata de la corrida      │
 └───────────────────────────────────────────────────────────────┘
```

*Figura 2. Pipeline visual de punta a punta.*

**Etapa 1 — Encontrar los objetos (detección):** Usamos detectores *open-vocabulary*: en lugar de venir entrenados con una lista fija de clases, reciben el nombre de lo que tienen que buscar como texto (por ejemplo, "a photo of a chair") y localizan en la imagen lo que coincide con esa descripción. Combinamos dos detectores de este tipo:

* **OWLv2** (basado en *transformer* - 960px): Para cada categoría le pasamos cuatro formas distintas de describirla ("a photo of a chair", "a chair", "a close-up photo of a chair", "a photo of a small chair"), y para 12 categorías utilizamos un sinónimo más natural (*curtain → window curtain*, *spectacles → eyeglasses*, *trousers → pants*, *television set → tv*, etc.). Todas esas variantes se evalúan en una sola pasada del modelo sobre la imagen, así que esto no multiplica el costo.
* **YOLO-Worldv2** (basado en *redes convolucionales* - 1024px) trabaja sobre el mismo vocabulario y también analiza versiones transformadas de la imagen (*test-time augmentation*).

Después **cruzamos las respuestas de los dos**.

* Si ambos encuentran el mismo objeto en el mismo lugar, **le tenemos más confianza:** Ya que el puntaje combinado es el mayor de los dos más un 30 % del menor, y la caja final es un promedio de ambas, con más peso para la de OWLv2.
* Si solo uno de los dos lo encuentra, le exigimos un puntaje más alto para aceptarlo, sobre todo en clases que solían dar falsos positivos (como lo son: *person*, *pizza*, *table*, *cabinet*).

Por último, aplicamos dos reglas más:

- **Puentes semánticos de LVIS:** LVIS anota algunos objetos con más de una etiqueta posible, así que si detectamos uno, también proponemos el otro.

> Por ejemplo, un guante de béisbol también cuenta como *glove*, y en un mueble de cocina *handle* y *doorknob* son prácticamente lo mismo.

- **NMS por clase:** Si quedaron varias cajas sobre el mismo objeto, nos quedamos con la de mayor puntaje. Para categorías que suelen aparecer apiladas (libros, platos, sillas, cajones) somos menos agresivos al borrar, para no fusionar una pila de libros en un solo libro.

> Solo pasan las detecciones con puntaje mayor o igual a **0,22**, un umbral que elegimos midiendo (ver 3.1).

**Etapa 2 — Recortar la silueta (segmentación):** Una caja es un rectángulo; la silueta exacta del objeto es una **máscara**: una imagen de unos y ceros que marca qué píxeles pertenecen al objeto.

Para obtenerla usamos SAM2 (versión Hiera *base_plus*): le damos la caja que encontró el detector (nunca una caja anotada) y nos devuelve la máscara del objeto que está adentro. Después la limpiamos en tres pasos:

1. La recortamos a la caja.
2. Le tapamos huecos chicos con una operación de "cierre" morfológico de 3×3 píxeles.
3. Le borramos los fragmentos sueltos de menos de 20 píxeles.

> Además, si dos detecciones de la misma clase terminaron con casi la misma máscara (IoU ≥ 0,88), nos quedamos solo con la de mayor puntaje. La caja final de cada objeto combina 70 % de la caja del detector y 30 % de la caja ajustada a la máscara. De esta forma corregimos bordes holgados sin perder partes del objeto que estén tapadas.

Guardamos la máscara basándonos en la consigna mediante un **RLE no comprimido en orden column-major**. En lugar de guardar píxel por píxel, recorremos la imagen columna por columna y anotamos el largo de cada tramo, en donde siempre comenzamos por los ceros.

* Verificamos sobre 2.178 máscaras reales que al decodificar se recupera exactamente la máscara original, y lo volvemos a verificar sobre todas las máscaras de la submission final.

**Etapa 3 — Describir cada objeto y sus relaciones:** De cada máscara calculamos:

- **Medidas básicas:** Área, qué proporción de la imagen ocupa, centro de masa y caja.
- **Ubicación y tamaño:** La casilla de la grilla 3×3 donde está y si es chico, mediano o grande.
- **Color dominante:** Tomamos los píxeles del objeto, los agrupamos en 3 colores con K-Means y nos quedamos con el grupo más grande. Para ponerle nombre a ese color buscamos el más parecido en una paleta fija de 12 colores, comparándolos en el espacio **CIE Lab**, donde la distancia entre colores se parece más a la diferencia que percibe el ojo humano que en RGB.

> Las relaciones entre objetos son las cinco que acepta el schema: *left_of*, *right_of*, *above*, *below* y *overlaps*. Exigimos un margen del 5 % del tamaño de la imagen, para no declarar "a la izquierda" por un solo píxel de diferencia.

Para no explotar en escenas con muchos objetos, calculamos como máximo 80 pares por imagen, y acá detectamos lo siguiente:

* **Bug:** En escenas muy cargadas, los 80 lugares se llenaban con pares de objetos superpuestos y la escena quedaba sin ninguna relación de tipo izquierda/derecha/arriba/abajo.
* **Resolución:** Reservamos al menos la mitad del cupo para pares de objetos **separados**, que son los únicos que pueden generar esas cuatro relaciones.

**Etapa 4 — Armar y validar el SceneJSON:** Cada campo indica su procedencia:

* Si lo **observó** un modelo: la categoría la da el detector (el consenso de OWLv2 y YOLO-World) y la máscara, SAM2.
* Si lo **derivamos** con una cuenta: área, posición, tamaño, color, relaciones, el puntaje (que combina los de los dos detectores) y la caja final (ajustada con la máscara).
* Si queda en `null` cuando no se sabe.

Además de validarlo contra el schema, chequeamos que sea coherente consigo mismo:

> Ejemplo: Que el área declarada coincida con la de la máscara y que cada "A a la izquierda de B" tenga su "B a la derecha de A".

**Etapa 5 — Dejar registro de todo (trazabilidad):** Cada etapa escribe una línea en un archivo de log (formato JSONL) con la imagen, cuánto tardó, qué parámetros usó, cuántos elementos recibió y devolvió, y si terminó bien o con error.

Aparte se guarda la configuración, la semilla (42) y las versiones de las librerías. Con eso podemos reconstruir cualquier corrida y, si una imagen sale mal, saber en qué etapa empezó el problema.

Si una etapa falla en una imagen, se registra el error, se genera un resultado "degradado" (por ejemplo, una escena vacía) y se sigue con la imagen siguiente, en lugar de cortar todo.

### 2.2 Preguntas y respuestas

El enunciado pide dos formas de responder:

* Una **determinista** (reglas fijas, que puede usar los campos estructurados de la pregunta).
* Otra **con un LLM**, que solo puede leer el texto de la pregunta.

Nuestra idea central fue que **ambos caminos terminen en el mismo lugar**: Ambos traducen la pregunta a un mismo formato intermedio (un JSON llamado `Query`) y ese `Query` lo resuelve siempre el mismo motor de reglas sobre el SceneJSON.

**El LLM nunca calcula la respuesta:** solo interpreta la pregunta y, como mucho, redacta una frase con un resultado que ya calculó el motor.

```
        MODO DETERMINISTA                          MODO CON LLM
 ┌───────────────────────────────┐     ┌───────────────────────────────────┐
 │ Pregunta + campos             │     │ SOLO el texto de la pregunta      │
 │ estructurados (type, class_en)│     │ (sin type/class_en, sin imagen)   │
 └──────────────┬────────────────┘     └─────────────────┬─────────────────┘
                ▼                                        ▼
 ┌───────────────────────────────┐     ┌───────────────────────────────────┐
 │ Mapeo directo + palabras      │     │ Qwen2.5-1.5B-Instruct (greedy)    │
 │ clave para el predicado       │     │ few-shot 100 % sintético          │
 │ ("encima", "a la derecha"...) │     │ → genera el JSON intermedio       │
 └──────────────┬────────────────┘     │ JSON inválido → reintento (×2)    │
                │                      │ → si falla: None → unsupported    │
                │                      │ Validación con el texto:          │
                │                      │ campo inválido o contradictorio   │
                │                      │ → se corrige y se registra        │
                │                      └─────────────────┬─────────────────┘
                └──────────────┐       ┌─────────────────┘
                               ▼       ▼
                 ┌─────────────────────────────────────┐
                 │  Query (pydantic, validado)         │
                 │  operation · categories · predicate │
                 │  attribute_name · compare_metric    │
                 └─────────────────┬───────────────────┘
                                   ▼
                 ┌─────────────────────────────────────┐
                 │ Normalización de categorías         │
                 │ (alias ES/EN + fuzzy matching)      │
                 │ execute(Query, SceneJSON) → Answer  │
                 │ (único lugar donde se calcula)      │
                 └─────────────────┬───────────────────┘
                   ┌───────────────┴────────────────┐
                   ▼                                ▼
       ┌───────────────────────┐   ┌─────────────────────────────────────┐
       │ Plantilla determinista│   │ Verbalización con LLM               │
       │ → `questions`         │   │ ¿menciona el valor calculado?       │
       └───────────────────────┘   │   sí → frase LLM │ no → plantilla   │
                                   │ Descripción: filtro antialucinación │
                                   │ en español → `questions_llm`        │
                                   └─────────────────────────────────────┘
```

*Figura 3. Los dos modos convergen en un mismo JSON intermedio y en un único motor que calcula.*

**Cómo se arma el `Query`.** Por ejemplo, "¿Cuántas instancias de *silla* hay en la imagen?" se convierte en `{"operation": "count", "categories": ["chair"]}`.

- **En el modo determinista:** La conversión es directa, porque la pregunta ya trae el tipo y la categoría. Solo hace falta deducir el tipo de relación buscando palabras como "encima" o "a la derecha" en el texto.
- **En el modo LLM:** Qwen2.5-1.5B (LLM utilizado) recibe únicamente el texto de la pregunta.

> Algunos ejemplos resueltos inventados por nosotros (*few-shot*, ninguno sale del benchmark) y la lista de categorías válidas.

> Corre en modo *greedy*: En donde siempre elige la palabra más probable, así que la misma pregunta da siempre la misma respuesta. Si no devuelve un JSON válido, se reintenta hasta dos veces, y si sigue fallando la pregunta queda como `unsupported`, sin inventar nada.

**Validación del JSON del LLM:** Antes de ejecutar el JSON que generó el LLM, lo validamos usando únicamente el mismo texto de la pregunta:

* Se normalizan sinónimos de la operación (por ejemplo, `existence` → `exists`) y las categorías al vocabulario.
* Si un campo es inválido o contradice algo que la pregunta dice explícitamente, se corrige con lo que indica el texto y queda registrado.

> Ejemplo: La pregunta empieza con "¿Cuántas…?" y el LLM devolvió `exists`, o el objeto entre comillas es "jarrón" y el LLM eligió *bowl*.

De esta forma, el LLM es quien genera el JSON y la validación funciona como un control de calidad (igual que el filtro antialucinaciones de las descripciones). En cada pregunta guardamos el JSON original del LLM y qué campos se corrigieron (`llm_interpretations.jsonl`), y en los resultados medimos por separado cuánto acierta el LLM solo y cuánto con la validación.

Verificamos con el código que las funciones de interpretación tienen **un solo parámetro**, el texto de la pregunta, así que no hay forma de que reciban la imagen ni los campos estructurados, ni siquiera por error.

**Cómo responde el motor:** Busca en el SceneJSON los objetos de la categoría pedida y calcula la respuesta con reglas explícitas:

- **Objetos poco confiables:** Por defecto ignora los objetos con puntaje menor a 0,24.
- **Conteo:** Usa un umbral algo más bajo (0,215) para no perder instancias, y si la instancia más confiable supera 0,60, descarta la cola de detecciones débiles (por debajo de 0,28, o del 30 % de ese puntaje si es mayor).
- **Varias instancias de la misma categoría:** En preguntas sobre posición, tamaño o relación, usa la de mayor puntaje. Si ninguna supera 0,24, toma la mejor por encima de 0,19.
- **No encuentra la categoría:** En preguntas de posición, tamaño, color, relación o comparación responde `unsupported` ("no tengo información suficiente"). En cambio, para existencia y conteo responde "no" o "0" con confianza baja, porque "no hay ninguna" sí es una respuesta válida.

Los nombres de categoría pasan por un normalizador que reconoce sinónimos en español e inglés, plurales y errores de tipeo chicos (con *fuzzy matching*). Si el LLM escribe un nombre que no existe, el resultado es `unsupported`, no un error.

**Redacción y control de alucinaciones.** En el modo LLM, el modelo puede reescribir la respuesta con una frase más natural, pero solo la aceptamos si menciona el valor que calculó el motor, de lo contrario, usamos la frase de plantilla.

* Para las descripciones, el LLM recibe un resumen en texto del SceneJSON (las 6 categorías con más objetos y sus cantidades), nunca la imagen.

Agregamos un **filtro antialucinaciones** ya que encontramos un caso real:

> En una escena con libros, perillas, una pileta, un enchufe, cajones y un sofá, Qwen escribió "tres sillas, tres escritorios y tres mesas".

El chequeo original no lo detectaba porque buscaba los nombres en inglés ("chair", "table") dentro de un texto en español.

Ahora el filtro busca el nombre **en español** de cada categoría que no está en la escena, usando una tabla de traducción de las 120. Si encuentra alguna, descarta el texto del LLM y usa la descripción de plantilla.

---

## 3. Resultados

Para medir sin hacernos trampa dividimos las 120 imágenes de desarrollo en dos grupos fijos (con semilla 42):

- **80 imágenes de *tuning*:** las usamos para elegir parámetros. Son como la guía de ejercicios.
- **40 imágenes de *hold-out*:** las usamos solo para reportar. Son el examen, que no vimos al elegir los parámetros.

Todas las métricas de detección y segmentación siguen las reglas LVIS: una detección cuenta como acierto si su IoU con el objeto real es de al menos 0,5.

Los gráficos de este reporte (Figuras 1, 4 y 5) los genera el propio notebook, en su sección final ("Figuras del reporte técnico"), a partir de las métricas guardadas y sin valores cargados a mano.

![Figura 4 — Barrido de umbral, oráculo SAM2 y experimentos de la Fase 8](figures/fig4_threshold_oracle_ablations.png)

*Figura 4.*

* *(a) Cómo cambian precisión, recall y F1 según el umbral, en tuning.*
* *(b) SAM2 con cajas perfectas vs. con las cajas de nuestro detector, en hold-out.*
* *(c) F1 en hold-out de cada alternativa probada en la Fase 8 frente a la configuración elegida (arriba, F1 de cajas y abajo, F1 de máscaras).*

### 3.1 Detección

El umbral de confianza decide desde qué puntaje aceptamos una detección. Es un compromiso:

- **Umbral bajo:** Encontramos más objetos (sube el recall), pero también aceptamos más errores (baja la precisión).
- **Umbral alto:** Pasa lo contrario.

El F1 resume los dos en un solo número, y elegimos el umbral que lo maximiza **en tuning**.

**Tabla 2 — Barrido del umbral de confianza en tuning (80 imágenes)**

| Umbral         | Precisión       | Recall           | F1               | Cobertura        |
| -------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| 0,15           | 0,6209           | 0,6993           | 0,6578           | 0,3628           |
| 0,18           | 0,6766           | 0,6828           | 0,6797           | 0,3710           |
| 0,20           | 0,7115           | 0,6718           | 0,6911           | 0,3755           |
| **0,22** | **0,7348** | **0,6636** | **0,6974** | **0,3887** |
| 0,25           | 0,7734           | 0,6271           | 0,6926           | 0,4021           |
| 0,30           | 0,8225           | 0,5887           | 0,6862           | 0,4384           |

El F1 se mantiene bastante estable entre 0,20 y 0,27, y el máximo está en **0,22**, el valor que adoptamos. Que el F1 no se desplome a los costados es una buena señal: el resultado no depende de haber acertado un umbral exacto.

**Tabla 3 — Detección en hold-out (40 imágenes), umbral 0,22**

| Métrica                                                    | Valor                                         |
| ----------------------------------------------------------- | --------------------------------------------- |
| **F1 de cajas**                                       | **0,6837**                              |
| Precisión / Recall                                         | 0,7404 / 0,6351                               |
| Aciertos (TP) / Falsas alarmas (FP) / Objetos perdidos (FN) | 442 / 155 / 254                               |
| Cobertura de evaluación                                    | 0,3999                                        |
| Recall por tamaño                                          | chicos 0,59 · medianos 0,73 · grandes 0,92  |
| Recall por frecuencia de categoría                         | raras 0,84 · comunes 0,70 · frecuentes 0,56 |

En el examen (hold-out) obtenemos un F1 de **0,6837**, por encima del 0,50 que pide la promoción. La cobertura de 0,40 significa que el 60 % de nuestras predicciones cayó en casos que LVIS no verificó, así que no se pudieron contar ni como acierto ni como error. Por eso la precisión de 0,74 hay que leerla como una estimación sobre la parte que sí se pudo evaluar.

> **Aclaración:** Las listas de categorías a las que el detector les afloja o les endurece el umbral (por ejemplo, *curtain* o *pizza*) salieron del análisis de errores sobre las imágenes de desarrollo, que incluyó el hold-out. No consultan anotaciones al predecir (son reglas fijas, iguales para cualquier imagen), pero el 0,6837 puede ser levemente optimista. La referencia independiente es el resultado en el test de Kaggle, cuyas imágenes nunca vimos.

### 3.2 Segmentación y oráculo SAM2

Con el F1 de máscaras solo no se puede saber de quién es la culpa cuando una máscara sale mal: si el detector dio una caja equivocada, SAM2 recorta algo equivocado aunque segmente perfecto. Para separar los dos errores hicimos una prueba de **oráculo**:

* Le brindamos a SAM2 las cajas perfectas, tomadas de las anotaciones, para ver cuánto rinde si el detector no se equivocara nunca.

Esto se hizo solo en una celda de evaluación, el pipeline real nunca ve anotaciones.

**Tabla 4 — F1 de máscaras en hold-out**

| Configuración                            | Precisión | Recall | F1 máscaras    | IoU medio de los aciertos | Cobertura |
| ----------------------------------------- | ---------- | ------ | --------------- | ------------------------- | --------- |
| Oráculo (cajas perfectas)                | 0,9313     | 0,9152 | **0,923** | 0,834                     | 0,983     |
| Pipeline real (cajas de nuestro detector) | 0,7071     | 0,6034 | **0,651** | 0,818                     | 0,401     |

La **conclusión más importante** de nuestro trabajo, se da al trabajar con cajas perfectas, ya que SAM2 llega a un F1 Score de 0,923.

Con nuestras cajas cae a 0,651, aunque **cuando acierta, la calidad de la silueta es prácticamente la misma** (IoU medio 0,834 vs. 0,818).

Por lo que podemos decir que SAM2 hace bien su trabajo, y casi todo lo que perdemos viene de que el detector no encontró el objeto o lo ubicó mal.

Y obtener la conclusión de que **el cuello de botella es el detector.** Por eso concentramos los experimentos en la detección.

### 3.3 Representación estructurada y QA

**Tabla 5 — Representación y preguntas**

| Componente      | Métrica                                                                | Valor                                      |
| --------------- | ----------------------------------------------------------------------- | ------------------------------------------ |
| SceneJSON       | Válidos contra el schema                                               | 180/180                                    |
|                 | Escenas que pasan el 100 % de los chequeos de consistencia              | 180/180 (score medio 1,0000)               |
|                 | Posición correcta vs. la calculada con la máscara real (420 aciertos) | 0,9881 (415/420)                           |
|                 | Tamaño correcto vs. el calculado con la máscara real (420 aciertos)   | 0,9810 (412/420)                           |
| Trazas          | Imágenes trazadas / errores registrados                                | 180 / 0                                    |
| QA determinista | conteo · existencia                                                    | 0,800 (8/10) · 1,000 (10/10)              |
|                 | relación · posición · tamaño                                       | 0,800 (8/10) · 0,800 (4/5) · 0,800 (4/5) |
|                 | Exactitud global (preguntas con respuesta única en las anotaciones)    | 0,85 (34/40)                               |
|                 | Tasa de `unsupported`                                                 | 0,050 (3/60)                               |
| QA con LLM      | JSON válidos                                                           | 100 % (60/60)                              |
|                 | LLM solo: tipo de pregunta / objetos correctos                          | 1,00 / 0,70 (n = 40)                      |
|                 | LLM + validación: tipo de pregunta / objetos correctos                 | 1,00 / 1,00 (n = 40)                       |
|                 | Preguntas en las que la validación corrigió algún campo              | 32 (de 60)                                |
|                 | Exactitud de punta a punta                                              | 0,85 (n = 40)                              |
|                 | Descripciones con alucinaciones (resultado final)                       | 0,0 (n = 20)                               |

Hay tres cosas para destacar:

- **Las propiedades derivadas son confiables:** Cuando el objeto está bien detectado, la posición y el tamaño que calculamos coinciden con los que da la máscara anotada en más del 98 % de los casos.
- **La interpretación con LLM llega al 100 %:** El LLM solo acierta el tipo de pregunta en 1,00 y los objetos en 0,70 de los casos; con la validación, la interpretación es correcta en el 100 % y llega **exactamente a la misma exactitud que el modo determinista** (0,85).

> Eso confirma el diseño: los errores que quedan no son de lenguaje sino de percepción.

- **Los 6 errores del modo determinista vienen de la percepción:** Hay dos conteos por debajo del real (*trousers* 2 en lugar de 4, *fork* 2 en lugar de 3), una posición *middle_left* en lugar de *center* y tres `unsupported` porque el detector no encontró el objeto (*strap*, *banner*, *elephant*).

### 3.4 Experimentos

Cada experimento cambia **una sola cosa** respecto de la configuración elegida y deja todo lo demás igual: mismas imágenes, misma semilla.

La alternativa solo se adopta si supera estrictamente a lo que ya teníamos, por lo que un empate no alcanza para justificar un cambio. Todos los resultados salen de la ejecución completa del notebook y quedan registrados en `experiments.csv`.

**Tabla 6 — Experimentos de la Fase 8 (hold-out, 40 imágenes)**

| # | Qué se probó                  | Alternativa vs. elegido                             | F1 alternativa      | F1 elegido | Diferencia | Costo                      | Decisión               |
| - | ------------------------------- | --------------------------------------------------- | ------------------- | ---------- | ---------- | -------------------------- | ----------------------- |
| 1 | Resolución de entrada de OWLv2 | tamaño real 640 px vs. agrandada a 960 px          | — (falla técnica) | 0,6837     | —         | —                         | Se mantiene 960         |
| 2 | Limpieza de máscaras           | solo recorte vs. recorte + cierre + filtro          | 0,6502 (máscaras)  | 0,6512     | −0,0010   | —                         | Se mantiene             |
| 3 | Tamaño de SAM2                 | Hiera small vs. base_plus                           | 0,6429 (máscaras)  | 0,6512     | −0,0083   | 0,587 vs. 0,735 s/img      | Se mantiene base_plus   |
| 5 | Descripciones del detector      | 1 template vs. 4 templates                          | 0,6809              | 0,6837     | −0,0028   | 0,88 vs. 1,13 s/img        | Se mantienen los 4      |
| 6 | Umbral                          | uno por categoría (97/120) vs. global 0,22         | 0,6319              | 0,6837     | −0,0517   | sin pasadas extra          | No se adopta            |
| 7 | Umbral                          | uno por grupo tamaño × frecuencia vs. global 0,22 | 0,6822              | 0,6837     | −0,0015   | sin pasadas extra          | No se adopta (ver 4.2)  |
| 8 | Segundo detector                | solo OWLv2 vs. OWLv2 + YOLO-World                   | 0,6350              | 0,6837     | −0,0486   | +0,142 s/img de YOLO-World | Se mantiene el consenso |

> Los costos de los Experimentos 3 y 5 son segundos por imagen, medidos en la misma celda para ambas opciones (en el 3 incluyen la evaluación de máscaras). En el Experimento 8, el umbral de OWLv2 solo se volvió a elegir en tuning (0,20), para comparar cada detector con su mejor umbral. Las diferencias se calculan con los F1 sin redondear, por eso pueden diferir en la última cifra de la resta de las columnas (por ejemplo, en el Experimento 6).

Ninguna alternativa le ganó a la configuración elegida, así que el pipeline final no cambió.

* Los Experimentos 2 y 3 confirman lo que mostró el oráculo: tocar SAM2 o la limpieza de máscaras mueve el F1 en milésimas, porque el problema está antes, en el detector.
* El Experimento 8 es el que más pesa: sin YOLO-World el detector pierde casi 5 puntos de F1.

También tuvimos que desechar algunos experimentos, ya que estos al tener reiterados intentos negativos, la decisión por parte del equipo fue descartarlos como es el caso del Experimento 4 *tiling*.

---

## 4. Discusión y análisis de errores

### 4.1 Qué funcionó y por qué

**Combinar dos detectores distintos (Experimento 8):** Fue el aporte más grande del trabajo, ya que con esto sucede lo siguiente:

* Con el consenso, el F1 pasa de 0,6350 a 0,6837 lo que da un aumento de (+0,0486) en esta métrica.
* Mejoran a la vez la precisión (0,7208 → 0,7404) y el recall (0,5675 → 0,6351).

La razón es que OWLv2 (un *transformer*) y YOLO-World (una red convolucional) "miran" la imagen de formas distintas y, por eso, se equivocan en casos distintos.

> Esto funciona como pedir una segunda opinión: Si ante dos razonamientos diferentes, ambos llegan a la misma conclusión, en este caso señalar el mismo objeto, es más probable que este esté ahí.

> Con esto disminuimos las falsas alarmas y encontramos más objetos.

La mejora aparece en todos los tamaños:

* La métrica de Recall sube de 0,52 a 0,59 en objetos chicos, de 0,69 a 0,73 en medianos y de 0,75 a 0,92 en grandes.
* El costo, 0,142 s más por imagen, es bajo para ese salto.

**Varias descripciones por categoría en lugar de *tiling*:** Para recuperar objetos chicos, lo primero que probamos fue el *tiling* que se basa en cortar la imagen en pedazos y detectar en cada uno, como hacer zoom. Lo cual falló dos veces.

* Al recortar, el modelo pierde el contexto que usa para reconocer las cosas (un tenedor se reconoce mejor si se ve el plato), y además hay que correr el detector varias veces por imagen.

**Alternativa**:  Planteamos resolver este problema desde el texto, ya que al describir cada categoría de cuatro formas distintas, todas serían evaluadas en una sola pasada. Si bien este aporte es chico, resulta positivo (0,6837 vs. 0,6809 con una sola descripción), a cambio de 0,25 s más por imagen.

* Los sinónimos cumplen una función parecida para los nombres de LVIS que un modelo entrenado con texto de internet reconoce peor (*television set*, *spectacles*, *fireplug*).

**Reglas propias de LVIS:** Algunas categorías de LVIS se solapan, como lo son el guante de béisbol también está anotado como *glove*, y en un mueble de cocina *handle* y *doorknob* son casi lo mismo.

* Si detectamos uno, proponemos también el otro, solo en los contextos donde tiene sentido y sin duplicar objetos que ya estaban. Así recuperamos aciertos que de otra forma se perdían.

**Borrar duplicados con cuidado en objetos apilados:** El NMS borra cajas repetidas sobre un mismo objeto.
Gracias al EDA, pudimos observar que dos objetos reales de la misma clase casi nunca se superponen mucho, pero en libros, platos, sillas o cajones sí pasa. Por lo que para esas clases somos menos agresivos al borrar, y así una pila de libros no termina detectada como un único libro.

**Separar "entender la pregunta" de "calcular la respuesta":** Un modelo de lenguaje chico (1.500 millones de parámetros) es bueno traduciendo una pregunta a una estructura, pero poco confiable para contar o comparar.

* Al limitarlo a generar un JSON que validamos, y al resolver ese JSON con el mismo motor de reglas que el modo determinista, obtuvimos 100 % de JSON válidos, la misma exactitud en los dos modos y ninguna alucinación en las descripciones finales.
* Como guardamos el JSON original del LLM, podemos medir cuánto resuelve el modelo por sí solo y cuánto corrige la validación, en lugar de mezclar las dos cosas en un solo número.

### 4.2 Qué no funcionó y por qué

**Experimento 1 — Procesar la imagen a 640 px en lugar de agrandarla a 960 px:** Nuestras imágenes miden como máximo 640 px de lado, pero el preprocesador de OWLv2 las completa hasta hacerlas cuadradas y las **agranda** a 960 × 960 antes de pasárselas al modelo.

* Ese agrandamiento no agrega información real: solo estira los mismos píxeles.
* Por ello configuramos el preprocesador para que entregara la imagen a 640 × 640, su tamaño real, sin agrandarla.

Pero el modelo directamente falló, por cómo funciona OWLv2:

* OWLv2 divide la imagen en cuadraditos de 16×16 píxeles (*parches*) y a cada uno le suma una "etiqueta de posición" aprendida durante el entrenamiento, para saber dónde está cada parche (*position embeddings*).
* Fue entrenado con imágenes de 960 px: 60 × 60 = 3.600 parches, más un elemento especial, da 3.601 posiciones.
* Si la imagen entra a 640 px salen 40 × 40 = 1.600 parches (1.601 con el especial), pero el modelo tiene 3.601 etiquetas de posición. Las cantidades no coinciden y el cálculo se rompe.

O sea, OWLv2 solo acepta entradas de 960 × 960, y el agrandamiento es obligatorio con este modelo. Para trabajar a otra resolución habría que adaptar esas etiquetas (interpolarlas) o usar un modelo entrenado a otra escala. Lo documentamos como falla técnica y mantuvimos 960 px.

**Experimento 6 — Un umbral distinto para cada categoría:** Hay categorías donde tenemos los siguientes casos:

* Perdemos objetos (convendría un umbral más bajo).
* Tenemos falsas alarmas (convendría uno más alto).

**Problemática:** Es de cantidad de datos, ya que con 80 imágenes de tuning, muchas categorías tienen apenas 5 a 10 ejemplos, y el umbral "óptimo" para tan pocos casos se ajusta a esos ejemplos puntuales en vez de a la categoría en general, es **sobreajuste**.

* En el hold-out el resultado es claramente peor (0,6319 vs. 0,6837).
* El recall sube, pero la precisión cae a 0,6042.

Por lo que los umbrales aprendidos dejan pasar muchas detecciones que en imágenes nuevas resultan falsas.

**Experimento 7 — Un umbral por grupo de tamaño y frecuencia:** Para tener más datos por umbral agrupamos las categorías en 9 grupos (chico/mediano/grande × frecuente/común/rara).

> Ejemplo: El grupo "chico y frecuente" tiene 456 objetos en tuning. Con el detector actual queda apenas por debajo del umbral global (0,6822 vs. 0,6837), así que no se adopta.

Con versiones anteriores del detector, esta técnica **mejoraba** el hold-out (de 0,6316 a 0,6544) y estaba medida correctamente: con imágenes separadas, contra el detector vigente y exigiendo una mejora estricta.

* Al llevarlo a Kaggle, nuestro puntaje público bajó de 0,6817 a 0,6609, y revertimos el cambio.

Entonces pasamos a cuestionarnos qué había sucedido, y ahí nace la siguiente pregunta a la que debíamos responder.

> ¿Por qué una mejora bien medida empeoró en el test? Nuestra explicación:

* Qué categoría cuenta como "frecuente" lo decidimos mirando las imágenes de desarrollo.
* Tanto el tuning como el hold-out salen de esas mismas 120 imágenes, así que comparten la misma mezcla de categorías. *El hold-out no podía darse cuenta del problema.*
* Si en las 60 imágenes de test la mezcla es otra, los umbrales más permisivos aprendidos para las categorías "frecuentes" dejan pasar falsas alarmas sin la ganancia de aciertos que los justificaba.

**Conclusión de este experimento:** La validación externa tiene la última palabra, aunque la mejora local esté bien medida. Además, este tipo de ajuste fino de umbrales es frágil: con nuestro detector final, la misma técnica ya no aporta nada.

### 4.3 Dónde se equivoca el sistema

![Figura 5 — Taxonomía de errores: recall por tamaño × frecuencia y top categorías con FN y FP](figures/fig5_error_taxonomy.png)

*Figura 5. Recall en hold-out por grupo de tamaño × frecuencia (n = cantidad de objetos reales) y las categorías con más objetos perdidos (FN) y más falsas alarmas (FP).*

**¿Por qué rinde peor en las categorías frecuentes?**

El análisis por frecuencia daba un resultado que a primera vista sorprende: *Perdemos más objetos de las categorías frecuentes* (Recall 0,56) que de las raras (0,84). Lo cual comprendemos de mejor forma al cruzarlo con el tamaño:

- **El grupo "chico y frecuente" es el problema:** Tiene recall 0,50 y es el más grande del hold-out (307 objetos), por sí solo explica 153 de los 254 objetos perdidos (60 %).
- **El grupo "grande y raro" no tiene problemas:** llega a 1,00.

Esto se da ya que las categorías frecuentes de este dataset son las que mayor aparición tienen, chicas y amontonadas, como lo son: libros, ruedas, zapatos, medias, almohadones.

> Un libro visto de canto ocupa apenas unos pocos parches de 16×16 píxeles, suele estar tapado en parte por otros y se confunde con su vecino.

Las categorías raras, en cambio, suelen ser objetos grandes y fáciles de distinguir que aparecen una sola vez. Por lo que, **no es que el detector "sepa menos" de las clases frecuentes:** si no que en este dataset, ser frecuente casi siempre significa ser chico y estar amontonado.

**Categorías con más objetos perdidos (FN) y su causa probable:**

- ***curtain* (20):** No tiene una forma definida y muchas veces viene en varios paños. LVIS anota cada paño por separado, pero el detector tiende a encerrar toda la cortina en una sola caja, que no se superpone lo suficiente con ninguno de los paños.
- ***broccoli* (16):** El mismo problema, LVIS anota cada ramillete y el detector ve "un brócoli" en todo el plato.
- ***book* (12):** Lomos finos, alineados en un estante y muy chicos es el caso típico de "chico y frecuente".
- ***chair* (11):** Suele estar tapada por mesas o personas, y sin las patas o el respaldo visibles deja de parecer una silla.
- ***mirror* (10):** Un espejo muestra lo que refleja, así que el modelo tiende a ver la escena reflejada en vez del objeto.

**Categorías con más falsas alarmas (FP) y su causa probable:**

- ***chair* (11):** También está entre las más perdidas, lo que sugiere sobre todo **errores de ubicación**, ya que una caja que encierra dos sillas, o media silla, cuenta a la vez como falsa alarma y como objeto perdido. El resto son confusiones con *sofa* y *bench*.
- ***pizza* (8):** Casi cualquier comida redonda en un plato activa el concepto, por eso ya estaba entre las categorías a las que les exigimos más puntaje.
- ***fork* (6):** Son objetos chicos y alargados, fáciles de confundir con *knife* o con partes de otros objetos.
- ***table* (6):** Cualquier superficie horizontal amplia (mesada, escritorio, mantel) puede activar la clase.

---

## 5. Conclusiones y trabajo futuro

Construimos un pipeline completo que va de cualquier imagen a un SceneJSON válido y consultable, sin usar anotaciones al predecir y dejando registro de cada paso.

* En imágenes que no usamos para ajustar nada, logramos un F1 de cajas de **0,6837** y de máscaras de **0,651**.
* La pieza que más aportó fue combinar dos detectores que se equivocan de formas distintas (+0,0486 de F1 frente a OWLv2 solo).
* Las 180 escenas son válidas y coherentes.
* En las preguntas, el LLM genera el JSON intermedio y, con la validación, la interpretación es correcta en el 100 % de los casos, sin calcular ni inventar respuestas; alcanza la misma exactitud que el modo determinista.

**Aprendizajes principales:** Es aquello que nos llevamos tras la realización de este trabajo práctico.

* **Medir cada parte por separado mostró dónde estaba el problema:** El oráculo de SAM2 (0,923 con cajas perfectas vs. 0,651 con las nuestras) dejó claro que el límite del sistema está en la detección, no en la segmentación.
* **Una mejora bien medida localmente puede no valer en la realidad:** El Experimento 7 mejoraba en nuestro hold-out y empeoró en Kaggle, ya que el ajuste dependía de la mezcla de categorías de las imágenes de desarrollo.

**Posibles mejoras:** Debido a la etapa del año, en caso de tener más tiempo y recursos para enfocarnos de lleno en este trabajo, identificamos estas posibles mejoras dentro del mismo.

1. **Hacer que OWLv2 acepte otras resoluciones:** Esto lo realizaríamos interpolando las etiquetas de posición. Lo cual podría solucionar la problemática que identificamos en el experimento 1:
   * Destrabándolo de forma que permitiría una segunda pasada a mayor resolución pensada para los objetos chicos y frecuentes, que hoy concentran el 60 % de los objetos perdidos.
2. **Validar los umbrales con varias particiones distintas (*k-fold*):** Calibrar con varias divisiones de los datos de desarrollo, cada una con su propia mezcla de categorías, y adoptar un cambio solo si mejora en todas.
   * Así habríamos anticipado la caída del Experimento 7 sin depender del leaderboard.
3. **Ida y vuelta entre detector y SAM2:** Usar la máscara de SAM2 para recalcular la caja y volver a evaluarla, para corregir cajas que agrupan dos objetos o que cubren uno solo en parte.
   * Ese tipo de error explica buena parte de las fallas en *chair*, *curtain* y *broccoli*.

---

## Anexo — Glosario

| Término                                              | Qué significa en este trabajo                                                                                                                                                                                  |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Ground truth (GT) / anotaciones**             | La respuesta correcta que trae el dataset: qué objetos hay y dónde. Solo se usa para medir, nunca para predecir.                                                                                              |
| **TP / FP / FN**                                | Acierto (encontramos un objeto que estaba) / falsa alarma (marcamos algo que no está) / objeto perdido (estaba y no lo encontramos).                                                                           |
| **Precisión**                                  | De lo que marcamos, qué parte era correcta: TP / (TP + FP).                                                                                                                                                    |
| **Recall**                                      | De lo que había, qué parte encontramos: TP / (TP + FN).                                                                                                                                                       |
| **F1** o **F1 Score**                     | Promedio armónico de precisión y recall: Solo es alto si los dos lo son.                                                                                                                                      |
| **IoU**                                         | Cuánto se superponen dos regiones: Área en común dividida por el área total que cubren entre las dos. 1 = idénticas, 0 = no se tocan. Una detección es acierto si su IoU con el objeto real es ≥ 0,5.    |
| **Umbral de confianza**                         | Puntaje mínimo que tiene que tener una detección para que la aceptemos (usamos 0,22).                                                                                                                         |
| **Cobertura**                                   | Qué porcentaje de nuestras predicciones cayó en casos que LVIS sabe evaluar. El resto se ignora.                                                                                                              |
| **Evaluación federada (LVIS)**                 | LVIS no revisó todas las categorías en todas las imágenes; por eso hay casos que no se pueden evaluar.                                                                                                       |
| **Open-vocabulary**                             | Detector al que se le dice qué buscar con texto, en lugar de tener una lista fija de clases.                                                                                                                   |
| **Prompt / template**                           | El texto que le pasamos al detector para cada categoría, por ejemplo "a photo of a {categoría}".                                                                                                              |
| **Transformer (ViT) / red convolucional (CNN)** | Dos familias de redes neuronales para imágenes: la primera analiza la imagen como una secuencia de parches; la segunda, con filtros que recorren la imagen. OWLv2 es del primer tipo y YOLO-World del segundo. |
| **NMS**                                         | Borra cajas repetidas sobre el mismo objeto y se queda con la de mayor puntaje.                                                                                                                                 |
| **Máscara**                                    | Imagen de unos y ceros que marca exactamente qué píxeles son del objeto.                                                                                                                                      |
| **RLE column-major**                            | Forma compacta de guardar una máscara: largos de tramos de ceros y unos, recorriendo la imagen columna por columna.                                                                                            |
| **Tuning / hold-out**                           | Imágenes para elegir parámetros (80) / imágenes reservadas solo para medir (40).                                                                                                                             |
| **Oráculo**                                    | Prueba en la que le damos a una etapa la entrada perfecta, para saber cuánto rendiría si la etapa anterior no se equivocara.                                                                                  |
| **Sobreajuste**                                 | Ajustar algo tanto a los datos de prueba que deja de funcionar con datos nuevos.                                                                                                                                |
| **Few-shot**                                    | Darle al LLM unos pocos ejemplos resueltos dentro del mismo pedido, para que imite el formato.                                                                                                                  |
| **Greedy**                                      | El LLM elige siempre la palabra más probable, de esta forma la misma entrada da siempre la misma salida.                                                                                                       |
| **Validación del JSON**                        | Control que revisa el JSON generado por el LLM contra el texto de la pregunta: corrige los campos inválidos o contradictorios y deja registro de cada corrección.                                             |
| **Alucinación**                                | Cuando el LLM menciona algo que no está en la información que recibió.                                                                                                                                       |
| **`unsupported`**                             | Respuesta del sistema cuando no tiene información suficiente; preferimos eso a inventar.                                                                                                                       |
