# Clasificación Automática de Escenarios Naturales mediante Redes Neuronales Profundas (Intel Image Classification)

**Asignatura:** Técnicas Avanzadas de Machine Learning I (`TLY1102`) — Evaluación Final Transversal (EFT)  
**Notebook Principal Ejecutable:** `notebooks/EFT_Intel_Clasificacion.ipynb`

---

## 1. Descripción del Problema de Negocio
Las plataformas de monitoreo ambiental, catalogación geográfica y gestión turística procesan miles de fotografías diarias sin etiquetar. Clasificar manualmente entornos naturales y urbanos es lento, costoso y propenso a inconsistencias humanas.

Este proyecto desarrolla un prototipo funcional de visión por computador basado en redes neuronales artificiales entrenadas desde cero (sin transferencia de aprendizaje ni modelos preentrenados), capaz de recibir una imagen de entrada y clasificarla automáticamente en 6 categorías: `buildings`, `forest`, `glacier`, `mountain`, `sea` y `street`.

### Variante Propia Definida
Para garantizar la autenticidad experimental y evaluar el comportamiento de las arquitecturas bajo restricciones realistas, se definió la siguiente variante del problema:
1. **Compresión espacial controlada ($64 \times 64$ px):** Redimensionamiento de las imágenes originales ($150 \times 150$ px) a $64 \times 64$ píxeles para evaluar la capacidad de extracción de características con menor costo computacional[cite: 8, 27].
2. **Partición estricta con semilla fija (`SEED = 42`):** División del conjunto `seg_train` en **80% Entrenamiento** (11.228 imágenes) y **20% Validación** (2.806 imágenes), manteniendo `seg_test` (3.000 imágenes) completamente aislado como conjunto de prueba final sin fuga de datos (*data leakage*)[cite: 26].
3. **Auditoría focalizada en clases visualmente ambiguas:** Análisis profundo de confusiones estructurales entre paisajes de alta similitud cromática y geométrica (`glacier` vs. `mountain` y `buildings` vs. `street`)[cite: 32].

---

## 2. Objetivos del Proyecto y KPIs

### Objetivo General
Construir, validar y comparar dos enfoques de aprendizaje profundo entrenados desde cero (Perceptrón Multicapa vs. Red Neuronal Convolucional) para la clasificación multiclase de escenarios naturales y urbanos.

### Objetivos Específicos y KPIs de Éxito
| Objetivo Técnico | KPI Definido | Meta Establecida | Resultado Obtenido |
| :--- | :--- | :--- | :--- |
| **Superar el piso lineal/denso** | Incremento de **Macro F1-Score** en Test respecto al modelo base (MLP) | $\ge +20\%$ puntos | **+29.68%** (`0.4968` $\rightarrow$ `0.7936`)[cite: 31] |
| **Desempeño equilibrado multiclase** | **Macro F1-Score** en Validación y Test | $\ge 0.75$ | **0.7926** (Val) / **0.7936** (Test)[cite: 31] |
| **Eficiencia paramétrica** | Reducción de parámetros entrenables frente al MLP | $\ge 50\%$ reducción | **-82.3%** (`6.45M` $\rightarrow$ `1.14M` parámetros) |
| **Explicabilidad del modelo** | Auditoría visual de errores críticos mediante mapas de calor | 100% trazable | Grad-CAM implementado sobre `Test #914`[cite: 34] |

---

## 3. Metodología Utilizada (CRISP-DM)
El flujo de trabajo sigue las 6 fases del estándar **CRISP-DM**, reflejadas secuencialmente en las secciones del notebook `notebooks/EFT_Intel_Clasificacion.ipynb`:

1. **Comprensión del Negocio:** Definición del problema de catalogación automática, alcance de 6 clases y selección del **Macro F1-Score en Validación** como métrica rectora para evitar sesgos hacia clases mayoritarias o fuga hacia el conjunto de prueba.
2. **Comprensión de los Datos:** Inspección del dataset *Intel Image Classification* (17.034 imágenes totales utilizadas en formato RGB de 3 canales)[cite: 26].
3. **Preparación de los Datos:** Redimensionamiento a `(64, 64, 3)`, normalización de píxeles al rango `[0, 1]` mediante capas `Rescaling(1./255)`, partición `80/20` con `seed=42` y optimización de lectura (`cache()` y `prefetch()`)[cite: 27, 28, 29].
4. **Modelamiento:** Implementación y entrenamiento desde cero de tres arquitecturas:
   * **Modelo Base (MLP):** Red densa (`Flatten` $\rightarrow$ `512` $\rightarrow$ `256` $\rightarrow$ `128` $\rightarrow$ `6`) con `Dropout(0.3)`[cite: 28].
   * **CNN Propia Base:** 3 bloques convolucionales (`32`, `64`, `128` filtros de $3\times3$, activación `ReLU`, `padding='same'`) intercalados con `MaxPooling2D((2,2))` y clasificador denso de `128` unidades.
   * **CNN Propia Regularizada:** Incorpora `Data Augmentation` (*RandomFlip*, *RandomRotation*, *RandomZoom*), `BatchNormalization`, regularización `L2(0.001)`, `Dropout(0.4)` y `EarlyStopping(patience=5)`[cite: 29].
5. **Evaluación:** Selección del modelo ganador exclusivamente mediante **Macro F1 en Validación**, comparación de curvas de aprendizaje, matriz de confusión en Test y explicabilidad **Grad-CAM**[cite: 30, 31, 32, 34].
6. **Despliegue y Documentación:** Exportación de los modelos entrenados en formato `.keras` dentro de `models/` y generación de evidencias gráficas reproducibles en `images/`.

---

## 4. Análisis Exploratorio de los Datos (EDA)
* **Distribución:** El dataset presenta un balance adecuado entre sus 6 clases (~2.200 a 2.500 imágenes por clase en entrenamiento y ~437 a 553 en prueba), lo que permite evaluar con precisión sin requerir sobremuestreo sintético[cite: 31].
* **Hallazgos Visuales (`images/eda_muestra.png`):** Al reducir la resolución a $64\times64$ px, los patrones macroscópicos (foliage verde en `forest`, horizonte marino en `sea`, trazado vial en `street`) permanecen distinguibles, mientras que los detalles finos de textura (nieve vs. roca gris en `glacier` y `mountain`) pierden nitidez[cite: 27, 34].

---

## 5. Desarrollo de Modelos, Regularización y Resultados

### Tabla Comparativa General
| Modelo | Arquitectura | Parámetros | Macro F1 (Val) | Macro F1 (Test) | Accuracy (Test) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Modelo Base (MLP)** | Densa (`512-256-128`) + `Dropout(0.3)` | 6.456.966 | 0.5040 | 0.4968 | 52.37% |
| **2. CNN Propia (Sin Reg.)** | 3 Bloques `Conv2D(32-64-128)` + `Dense(128)` | **1.142.726** | **0.7926** | **0.7936** | **79.47%** |
| **3. CNN Propia (Regularizada)** | `DataAug` + `BatchNorm` + `L2` + `Dropout(0.4)` | 1.143.622 | 0.7533 | 0.7590 | 75.73% |[cite: 28, 29, 31]

### Análisis de Regularización y Selección (`images/curvas_regularizacion_cnn.png`)
* **Contraste en curvas:** La **CNN Sin Regularización** alcanza ~98% de *accuracy* en entrenamiento frente a ~79.5% en validación, evidenciando sobreajuste (*overfitting*) con incremento de `val_loss` desde la época 6[cite: 30]. Al incorporar *Data Augmentation*, *BatchNormalization*, *L2* y *Dropout(0.4)*, la brecha entre entrenamiento y validación desaparece (eliminando el sobreajuste), pero la penalización simultánea sobre imágenes de baja resolución ($64\times64$ px) generó inestabilidad en los gradientes y subajuste (*underfitting*)[cite: 30, 31].
* **Decisión Técnica:** Aplicando el criterio predefinido de **Macro F1 en Validación**, se selecciona la **CNN Propia Base (`0.7926`)** como modelo ganador para evaluación final[cite: 31].

### Desempeño por Clase en Test — Modelo Ganador (`CNN Propia`)
| Clase | Precision | Recall | F1-Score | Soporte | Interpretación Técnica |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`forest`** | 0.83 | 0.98 | **0.90** | 474 | Excelente detección por patrón cromático y textura densa[cite: 31]. |
| **`street`** | 0.85 | 0.77 | **0.81** | 501 | Alta precisión; confusiones menores con `buildings` (50 casos)[cite: 31, 32]. |
| **`sea`** | 0.77 | 0.82 | **0.80** | 510 | Buen reconocimiento de líneas horizontales y tonos azules[cite: 31]. |
| **`mountain`** | 0.73 | 0.80 | **0.76** | 525 | Atrae falsos positivos desde `glacier` por similitud de silueta[cite: 31, 32]. |
| **`buildings`** | 0.79 | 0.71 | **0.75** | 437 | 49 imágenes confundidas con `street` por presencia de fachadas urbanas[cite: 31, 32]. |
| **`glacier`** | 0.80 | 0.69 | **0.74** | 553 | Clase más difícil: 102 casos clasificados como `mountain`[cite: 31, 32]. |

---

## 6. Explicabilidad (Grad-CAM) y Auditoría de Error Concreto
Al inspeccionar la matriz de confusión (`images/matriz_confusion_final.png`), el error predominante ocurre en la clase **`glacier`**, donde 102 imágenes fueron predichas como **`mountain`**[cite: 32].

Se auditó el caso **`Test #914`** (etiqueta real: `glacier`, predicción: `mountain` con `53.3%` de confianza) mediante **Grad-CAM** (`images/auditoria_gradcam_error.png`)[cite: 34]:
1. **Zona activada:** El mapa de calor muestra alta activación en las crestas rocosas del horizonte y en la ladera oscura del primer plano inferior izquierdo, ignorando la escasa nieve residual[cite: 34].
2. **Explicación plausible:** En fotografías de valles glaciares tomadas desde ángulos abiertos sin grandes masas de hielo en primer plano, la compresión a $64\times64$ px difumina los tonos celestes/blancos del hielo, haciendo que el contorno montañoso domine la activación de los filtros convolucionales[cite: 34].
3. **Prueba propuesta para validación:** Ejecutar un experimento de ablación aumentando la resolución de entrada a **$128\times128$ px** y aplicando regularización progresiva moderada (`Dropout(0.25)` sin L2 en capas convolucionales) para verificar si la mayor densidad de píxeles permite distinguir la textura del hielo frente a la roca.

---

## 7. Estructura del Proyecto y Reproducibilidad

```text
TLY1101-EP1-Intel-Dataset/
├── data/
│   ├── seg_train/                    # 14.034 imágenes (80% Train / 20% Val)
│   └── seg_test/                     # 3.000 imágenes (Test aislado)
├── notebooks/
│   ├── EP1_Intel_MLP.ipynb           # Iteración 1: Exploración inicial MLP
│   ├── EP2_Intel_CNN.ipynb           # Iteración 2: Preparación de tensores CNN
│   ├── EP3_Intel_CNN.ipynb           # Iteración 3: Experimentación previa
│   └── EFT_Intel_Clasificacion.ipynb # NOTEBOOK PRINCIPAL EJECUTABLE (EFT Final)
├── models/
│   ├── mlp_intel_model.keras         # Modelo Base MLP guardado
│   ├── cnn_intel_mejorada.keras      # Modelo CNN Regularizada guardado
│   └── cnn_intel_ganador.keras       # Modelo Final Seleccionado (CNN Propia)
├── images/
│   ├── eda_muestra.png               # Muestra preprocesada 64x64 px
│   ├── curvas_regularizacion_cnn.png # Contraste Overfitting vs. Regularización
│   ├── matriz_confusion_final.png    # Matriz de confusión en Test (3.000 imgs)
│   └── auditoria_gradcam_error.png   # Mapa de calor Grad-CAM (Test #914)
├── requirements.txt                  # Dependencias del entorno virtual
└── README.md                         # Documentación técnica del proyecto