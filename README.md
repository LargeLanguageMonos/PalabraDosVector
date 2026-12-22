# 🧠 Word2Vec Skip-gram con PyTorch

Esta práctica de **Procesamiento de Lenguaje Natural** implementa desde cero el modelo **Word2Vec Skip-gram** con **PyTorch** y lo entrena sobre un corpus de 251 frases en español.

Dado una palabra central, el modelo aprende a predecir las palabras de su contexto. Como resultado se obtiene una matriz de **embeddings** en la que las palabras que aparecen en contextos parecidos tienen vectores parecidos. Después se estudian los vecinos más cercanos, se resuelven analogías y se analiza la influencia de los hiperparámetros.

```text
dataset de frases
        ↓
tokenización y vocabulario
        ↓
pares (centro, contexto)
        ↓
modelo Skip-gram (Embedding + Linear)
        ↓
entrenamiento con CrossEntropyLoss y Adam
        ↓
vecinos, analogías y estudio de hiperparámetros
```

## 🎯 Objetivos

- Leer el dataset y construir el vocabulario.
- Generar los pares (palabra central, palabra de contexto) con una ventana deslizante.
- Implementar el modelo Skip-gram con `nn.Embedding` y `nn.Linear`.
- Entrenar el modelo con mini-batches mediante `DataLoader`.
- Obtener los vecinos más cercanos de varias palabras con la similitud del coseno.
- Resolver analogías con aritmética de vectores.
- Estudiar cómo influyen la ventana, la dimensión, las épocas, la tasa de aprendizaje y el tamaño de lote.

## 🧠 Conceptos principales

### Skip-gram

Skip-gram predice las palabras del contexto a partir de la palabra central. Con una ventana `N = 2`, en la frase `el perro ladra fuerte` la palabra central `ladra` genera los pares `(ladra, el)`, `(ladra, perro)` y `(ladra, fuerte)`.

CBOW hace lo contrario: predice la palabra central a partir de su contexto. Skip-gram suele funcionar mejor con palabras poco frecuentes.

### Estructura del modelo

1. **`nn.Embedding(V, D)`:** tabla de `V` filas (una por palabra del vocabulario) y `D` columnas. La fila de cada palabra es su embedding y se entrena.
2. **`nn.Linear(D, V)`:** convierte el embedding en una puntuación (*logit*) por cada palabra del vocabulario.
3. **Softmax:** convierte esas puntuaciones en probabilidades. Va incluida en `nn.CrossEntropyLoss`, por lo que el modelo devuelve los logits.

$$
P(w_c \mid w_t) = \frac{\exp(\mathbf{u}_{w_c}^\top \mathbf{v}_{w_t})}{\sum_{w=1}^{V}\exp(\mathbf{u}_{w}^\top \mathbf{v}_{w_t})}
$$

### Similitud del coseno

Mide el ángulo entre dos vectores. Se usa para buscar los vecinos más cercanos de una palabra.

$$
\cos(\theta) = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert \cdot \lVert\mathbf{b}\rVert}
$$

### Analogías

La analogía `a : b :: c : ?` se resuelve buscando la palabra más cercana al vector `b − a + c`, excluyendo `a`, `b` y `c`.

## 🏗️ Proceso realizado

### 1. Lectura y vocabulario

- Se lee `data/dataset_word2vec.txt` (una frase por línea).
- Se pasa a minúsculas y se tokeniza con la expresión regular `[^\W\d_]+`, que conserva letras acentuadas y la `ñ`.
- Se construye el vocabulario con las palabras únicas: **356 palabras** en **251 frases**.

### 2. Pares (centro, contexto)

Para cada palabra de cada frase se emparejan las palabras situadas a distancia `≤ VENTANA`. Los contextos no cruzan de una frase a otra. Con `VENTANA = 2` se generan **3086 pares**.

### 3. Modelo y entrenamiento

| Hiperparámetro | Valor base |
|---|---:|
| `VENTANA` | 2 |
| `DIMENSION` | 32 |
| `EPOCAS` | 100 |
| `BATCH_SIZE` | 256 |
| `LEARNING_RATE` | 0.01 |

Se usa `Adam` y `CrossEntropyLoss`. La pérdida final de la configuración base es **2.6782**.

## 📁 Estructura del proyecto

```text
PalabraDosVector/
├── word2vec.ipynb                    # Notebook principal con explicaciones y análisis
├── word2vec_DEFENSA.ipynb            # Versión compacta para la defensa
├── data/
│   └── dataset_word2vec.txt          # Dataset: 251 frases en español
├── img/
│   ├── cbow.png                      # Arquitectura CBOW
│   └── skipgram.png                  # Arquitectura Skip-gram
├── Practica_word2vec_skip-gram.pdf   # Enunciado de la práctica
├── pyproject.toml                    # Dependencias y configuración del proyecto
├── uv.lock                           # Versiones bloqueadas de las dependencias
├── .python-version                   # Versión de Python utilizada
├── .gitignore
├── LICENSE
└── README.md
```

## 📈 Resultados

### Vecinos más cercanos (configuración base)

| Palabra | Vecinas más cercanas |
|---|---|
| `perro` | `gato`, `coche`, `italia` |
| `parís` | `madrid`, `roma`, `montaña` |

El notebook muestra los 5 vecinos de 8 palabras (`perro`, `gata`, `coche`, `parís`, `francia`, `rey`, `niño`, `madrid`).

### Analogías (configuración base)

| Analogía | Primera respuesta | ¿Acierta? |
|---|---|:---:|
| `parís : francia :: madrid : ?` | `palacio` | ❌ |
| `madrid : españa :: roma : ?` | `italia` | ✅ |
| `perro : perra :: gato : ?` | `gata` | ✅ |
| `rey : reina :: niño : ?` | `niña` | ✅ |

### Influencia de los hiperparámetros

Se entrenaron **23 configuraciones**, cambiando un solo hiperparámetro cada vez respecto a la base (salvo las dos combinadas). La tabla recoge una selección; el resto está en el notebook.

| Configuración | Pérdida | Analogías acertadas |
|---|---:|:---:|
| **base** (2, 32, 100, 0.01, 256) | 2.623 | 3/4 |
| ventana 1 | 2.272 | 1/4 |
| ventana 4 | 2.848 | 3/4 |
| dimensión 4 | 3.915 | 0/4 |
| dimensión 16 | 2.658 | 1/4 |
| dimensión 128 | 2.684 | 0/4 |
| épocas 10 | 3.412 | 1/4 |
| épocas 300 | 2.619 | 3/4 |
| lr 0.001 | 3.495 | 0/4 |
| lr 0.1 | 3.204 | 2/4 |
| batch 32 | 2.622 | 3/4 |
| batch 1024 | 2.864 | 0/4 |

La pérdida no es comparable entre ventanas distintas, porque cambia el conjunto de pares.

## 🔎 Conclusiones

1. **La configuración base acierta 3 de las 4 analogías.** `parís : francia :: madrid : ?` no la acierta ninguna de las 23 configuraciones: en el corpus `parís` y `francia` solo aparecen juntas en una frase.
2. **Si el modelo hace pocas actualizaciones o demasiado pequeñas, no llega a aprender.** Con 10 épocas, `lr = 0.001` o `batch 1024` los resultados son palabras sin relación y empeora la pérdida.
3. **Si se entrena de más o con un paso demasiado grande, tampoco mejora.** De 100 a 300 épocas la pérdida apenas cambia, y con `lr = 0.1` sube a 3.20.
4. **Si la ventana es 1, solo se ven los vecinos inmediatos y los resultados empeoran.** Tiene la pérdida más baja, pero solo acierta 1 analogía en vez de 3. Con ventana 3 o más aparece `españa` entre los vecinos de `parís`; no hay mejora clara de 3 a 6 porque las frases miden 4.6 palabras de media.
5. **Si la dimensión es muy pequeña o muy grande, los resultados empeoran.** Con 4 y 8 componentes no hay sitio para las relaciones, y con 64 a 256 no hay datos suficientes. La dimensión 32 es el mejor equilibrio.
6. **Combinar valores que funcionan por separado no garantiza mejorar.**

## ⚠️ Limitaciones

- Cada configuración se entrenó una sola vez con la semilla 42, por lo que solo se consideran diferencias grandes.
- La pérdida no mide la calidad semántica: la ventana 1 tiene la menor pérdida y casi las peores analogías.
- El corpus es pequeño (356 palabras), con frases cortas y sintéticas.

## ⚙️ Requisitos

- Python 3.12 o superior.
- PyTorch.
- NumPy.
- ipykernel.
- uv, recomendado para instalar las dependencias del proyecto.

## 🚀 Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone https://github.com/LargeLanguageMonos/PalabraDosVector
cd PalabraDosVector
```

### 2. Instalar las dependencias

```bash
uv sync
```

### 3. Ejecutar el notebook

Abrir [word2vec.ipynb](word2vec.ipynb) en VS Code o JupyterLab, seleccionar el entorno virtual como kernel y ejecutar las celdas en orden.

También se puede iniciar JupyterLab mediante:

```bash
uv run --with jupyter jupyter lab
```

La sección 10 entrena 23 modelos y tarda unos 3-4 minutos.

## 📦 Entregables

- **Código fuente y explicaciones:** [word2vec.ipynb](word2vec.ipynb).
- **Versión compacta para la defensa:** [word2vec_DEFENSA.ipynb](word2vec_DEFENSA.ipynb).
- **Informe de hallazgos:** README.

## 🛠️ Tecnologías utilizadas

- **Python 3.12**.
- **PyTorch** para el modelo, el entrenamiento y la similitud del coseno.
- **NumPy**.
- **Jupyter / ipykernel** para ejecutar el notebook.

## 👤 Autor

- **👨‍💻 Pablo Cabeza Lantigua**: [pabcablan](https://github.com/pabcablan)
- **👨‍💻 Juan Diego González Noguera**: [juand4569](https://github.com/juand4569)

## 📄 Licencia

Este proyecto se distribuye bajo la licencia indicada en [LICENSE](LICENSE).
