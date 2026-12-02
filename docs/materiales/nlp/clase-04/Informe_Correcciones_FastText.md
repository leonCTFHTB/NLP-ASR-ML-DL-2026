# Informe de correcciones: clase 4, fastText

Fecha: 1 de diciembre de 2026.

Se revisó «1 - Introducción al NLP - Parte 3 - FastText.ipynb». Se utilizó el ZIP efectivamente adjunto, **clase-4.zip**, con **20 imágenes**; la mención a clase-3.zip en el mensaje se interpretó como una referencia al nombre anterior. Las 20 imágenes se regeneraron. El título comienza en **4.**, las secciones abarcan **4.1–4.12** y las figuras **4.1–4.20**.

La redacción y las ilustraciones siguen el modelo visual de la clase de YOLO26 indicada, con fondo oscuro, lavanda, azul, durazno y dorado. Los notebooks de referencia se utilizaron solamente como referencia.

## Correcciones conceptuales y de implementación

| Tema | Corrección | Sección |
|---|---|---|
| Nombre y alcance | Se utiliza fastText. Se distinguen representaciones no supervisadas, clasificación supervisada y laboratorio didáctico. | 4.1 |
| Comparación con Word2Vec y GloVe | Compartir por escritura es una vía adicional; los modelos por palabra también pueden aprender relaciones por contexto. | 4.1 |
| Morfología | Los n-gramas son subcadenas solapadas. No se les atribuye una identificación garantizada de raíces, sufijos o significado. | 4.2 |
| Marcas y conteos | Se incorporan las fronteras, longitudes imposibles, caso n=1 y multiplicidad. Gato tiene 10 ocurrencias con n=3..6; conocido, añade una fila léxica y consulta 11 entradas. | 4.2 |
| Unicode | Se separan extracción por caracteres y hash sobre bytes UTF-8. NFC y minúsculas son decisiones del laboratorio. | 4.2–4.3 |
| Identidad de filas | El ID léxico de `gato`, el n-grama interno `gato` y el delimitado `<gato>` son características distintas. | 4.3.1 |
| Suma y promedio | Se diferencia la suma de la formulación del artículo del promedio de la API. El laboratorio utiliza promedio en entrenamiento y consulta. | 4.3.2 |
| Hashing | Se implementa el hash uint32 con bytes signed-int8 de la referencia. Se distinguen ocurrencias, cadenas distintas y buckets ocupados; no se eliminan repeticiones. | 4.3 |
| Memoria | Se calcula la reserva de ambas tablas FP32 sin confundirla con gradientes, estado del optimizador o memoria total del proceso. | 4.4 |
| Contexto | Ventanas unidimensionales por oración, exclusión por posición central y conservación de palabras repetidas. | 4.4 |
| Bolsas por lotes | Dataset recibe sus datos. Se utiliza include_last_offset=True y offsets de longitud B+1, con verificación de suma y promedio. | 4.5 |
| Softmax y SGNS | SGNS es un objetivo binario diferente. Sus sigmoides no son una distribución normalizada sobre el vocabulario. | 4.6 |
| Ruido | Se documenta el exponente 0,5 del código fastText 0.9.3 consultado. Se permiten negativos repetidos, se rechaza el positivo y se trata el caso sin candidatos. | 4.6.2 |
| Formas de tensores | squeeze(-1) conserva B y K cuando alguno vale uno. | 4.6.3 |
| Gradientes | Se verifica el promedio, la multiplicidad, la acumulación por fila, las tablas separadas, BCE equivalente y una diferencia finita. | 4.6.4–4.6.5 |
| Optimizador | AdamW tiene weight_decay=0 explícito; se diferencia del SGD nativo y se verifica que las filas no usadas conservan la inicialización. | 4.7 |
| Pérdidas | La media online se pondera por pares. La evaluación fija incluye época cero y negativos constantes para comparar estados. | 4.7 |
| OOV | Se componen todos los fragmentos permitidos, incluso si su cadena no fue vista. La cobertura exacta se distingue de la coincidencia de bucket. Un vector existente no garantiza calidad. | 4.8 |
| Visualizaciones | Coseno en dimensión original, PCA con varianza explicada y normas sin atribuirles causalidad. El coseno de un vector cero es NaN. | 4.8 |
| Contribuciones | Las proyecciones firmadas por ocurrencia se separan de las normas individuales y se comprueba su suma algebraica. | 4.8 |
| Formatos | .vec exporta vectores del vocabulario; el modelo .bin conserva la estructura necesaria para componer consultas subléxicas. | 4.8.3 |
| Clasificación | La salida predice etiquetas. Se explican valores por modo, pérdida de orden y n-gramas de palabras. Se elimina la garantía de equivalencia con RNN/CNN. | 4.9 |
| BPE | Se contrasta segmentación con fusiones aprendidas frente a características solapadas, sin prometer morfemas ni contextualización automática. | 4.10 |
| Contraste nativo | Se comprueban extracción, IDs y promedio. Se documentan las diferencias de actualización del modo no supervisado y de autograd. | 4.11 |
| Fuentes | Artículos primarios, documentación, API de PyTorch y versión identificada del código fuente. | 4.12 |

## Evidencia de ejecución

Las **15 celdas de código** se ejecutaron consecutivamente en un espacio de nombres limpio de **IPython InteractiveShell dentro del mismo proceso**, sin kernel Jupyter separado. Los notebooks conservan las salidas reales y no contienen salidas de error. Se utilizó CPU, float32 para el entrenamiento principal y float64 para el ejemplo de derivadas.

| Dato observado | Valor |
|---|---:|
| Oraciones | 8 |
| Tokens | 72 |
| Palabras del vocabulario | 45 |
| Pares dirigidos por posiciones | 240 |
| Radio fijo | 2 |
| Rango de n-gramas de caracteres | 3–6 |
| Cadenas de n-gramas distintas | 588 |
| Buckets reservados | 4096 |
| Buckets ocupados por cadenas vistas | 550 |
| Buckets con más de una cadena | 38 |
| Filas de entrada asignadas | 4141 |
| Dimensión | 32 |
| Bytes de pesos FP32 de ambas tablas | 535808 |
| Negativos por par | 5 |
| Tamaño máximo de lote | 64 |
| Épocas | 60 |
| Estados registrados, incluida época cero | 61 |
| Filas de entrada nunca usadas, conservadas sin cambios | 3546 |
| SGNS fijo de entrenamiento inicial | 4.158882618 |
| SGNS fijo de entrenamiento final | 1.248733759 |
| Fracción de varianza PCA en dos componentes | 0.575275 |

La disminución de SGNS corresponde a pares y negativos fijos del corpus de entrenamiento; no mide calidad semántica ni generalización. El clasificador separado ajusta solo dos textos. Su exactitud de entrenamiento de 1,0 se identifica expresamente como demostración mínima y no se presenta como evaluación sobre datos nuevos.

### Ejemplo numérico independiente

Con IDs de entrada [0,0,1], z0=(1,0), z1=(0,2), salida positiva (1,0) y negativa (0,1), el promedio es (2/3,2/3) y ambos logits valen 2/3.

| Magnitud | Resultado verificado |
|---|---|
| Promedio de entrada | (0,666667; 0,666667) |
| Pérdida | 1.495406840 |
| Gradiente del promedio | (−0,339244; 0,660756) |
| Gradiente de la fila repetida | (−0,226162; 0,440504) |
| Gradiente de la fila única | (−0,113081; 0,220252) |

Se contrastaron las fórmulas con autograd, una diferencia finita y BCE calculada desde los logits. También se comprobó que el papel de negativa actualiza la tabla de salida, sin confundirla con la de entrada.

### Cobertura de consultas nuevas

| Consulta | Ocurrencias de fragmentos | Cadenas exactas vistas, contando ocurrencias | Ocurrencias con bucket visto |
|---|---:|---:|---:|
| juegan | 18 | 11 | 11 |
| perrito | 22 | 7 | 13 |
| qzxvñ | 14 | 0 | 4 |

El último caso permite observar por qué una coincidencia de bucket no demuestra que la cadena se haya visto. Las filas no entrenadas también conservan parámetros iniciales. La consulta vacía devuelve un vector cero según la política declarada; su coseno no está definido.

### Contraste con el módulo fasttext

Se utilizó la distribución binaria **fasttext-wheel 0.9.2**. Se entrenó un modelo diminuto con el corpus incluido, un hilo y dimensión ocho, exclusivamente para contrastar su API. Los IDs se obtuvieron del propio diccionario nativo.

| Consulta | IDs y cadenas | Filas activas | Error máximo al reconstruir el promedio |
|---|---|---:|---:|
| gato | Coinciden | 11 | 7.451e-09 |
| niño | Coinciden | 11 | 3.725e-09 |
| gatunos | Coinciden | 22 | 3.725e-09 |
| a | Coinciden | 1 | 0.000e+00 |
| &lt;/s&gt; | Coinciden | 1 | 0.000e+00 |

La versión **0.9.3** corresponde a la distribución fuente oficial inspeccionada para analizar extracción, hashing, ruido y actualizaciones. No se afirma haber instalado ni ejecutado esa versión en el contraste binario. Los hashes SHA-256 de los cinco archivos consultados están en `verificacion.json`.

El entrenamiento PyTorch usa la derivada exacta de un promedio, AdamW sin decaimiento, ventanas fijas y probabilidades directas de ruido. El código nativo consultado utiliza SGD, ventana dinámica, subsampling y una tabla discreta de ruido; su normalización de gradiente depende del modo. La paridad de consulta no implica equivalencia de entrenamientos.

## Imágenes y archivos portables

Se regeneraron e integraron las 20 imágenes: a0, a00, a1–a5 y c1–c13. Se conservaron los nombres; el inventario relaciona su orden de lectura con las figuras. Las correcciones incluyen una ventana NLP unidimensional, fronteras simples `<` y `>`, fila léxica separada, multiplicidad y una explicación de cobertura OOV coherente con los diagnósticos.

El notebook principal incorpora las 20 imágenes. La variante para GitHub utiliza rutas relativas `clase-4/archivo.png`, en lugar de las rutas originales a clase-3 y Google Drive. La carpeta `clase-4` debe permanecer al mismo nivel que esa variante al integrarla en el generador del sitio.

Las ilustraciones son conceptuales. Las ecuaciones exactas están en Markdown y los valores de tablas y gráficas proceden de Python. Se incluyen cuatro HTML independientes con Plotly incorporado y cuatro PNG calculados de respaldo: curva SGNS, PCA, cosenos originales y normas de filas. Los HTML se abren sin servidor ni CDN. En visores estáticos pueden mostrarse los PNG sin los controles de Plotly.

El laboratorio principal no descarga datos ni pesos y no requiere Google Drive. El bloque nativo es opcional: se omite explícitamente cuando el módulo no está instalado. Su corpus de contraste también se genera a partir del texto incluido.

## Entregables y versiones

| Archivo | Uso |
|---|---|
| 4_FastText_Corregido.ipynb | Notebook ejecutado con imágenes incorporadas |
| clase-4_Imagenes_Corregidas.zip | Las 20 imágenes en la carpeta clase-4 |
| Clase_4_FastText_Paquete_GitHub.zip | Variante relativa, imágenes, código, gráficas y registros |
| Informe_Correcciones_FastText.md | Este informe |

Versiones observadas:

- torch: `2.15.0+cpu`
- numpy: `2.3.5`
- pandas: `2.2.3`
- plotly: `7.2.0`
- fasttext-wheel: `0.9.2`

Los rangos de requirements son orientativos y no representan pruebas de todas las combinaciones. El archivo nativo opcional identifica la distribución efectivamente utilizada; su disponibilidad depende de la plataforma y de Python. La semilla favorece repetir condiciones, sin garantizar igualdad entre todas las versiones o dispositivos.

El paquete incluye cinco CSV de inspección, los datos NumPy sin objetos pickle, la configuración, los prompts finales, el inventario y la verificación. No se incluyen las ilustraciones originales ni código de terceros descargado como referencia.
