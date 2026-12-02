# Informe de correcciones: clase 3, GloVe

Fecha: 1 de diciembre de 2026.

Se revisó «1 - Introducción al NLP - Parte 2 - GloVe.ipynb» y se regeneraron las **17 imágenes** de `clase-3.zip`. La numeración principal comienza en **3.**; las secciones siguen **3.1–3.10** y las figuras **3.1–3.17**. Las referencias de YOLO26 y Whisper se utilizaron como modelos de estilo.

## Cambios principales

| Tema | Corrección realizada | Sección |
|---|---|---|
| Comparación con Word2Vec | Se elimina la caracterización universal de «miopía» y de softmax completo obligatorio; se distinguen SGNS y softmax jerárquico. | 3.1 |
| Información global | Se aclara que GloVe agrega coocurrencias locales del corpus; no accede por ello a toda relación entre documentos. | 3.1–3.2 |
| Conteos | Se precisan radio, límites de oración, dirección del contexto, pesos por distancia y contribuciones de posiciones repetidas a la diagonal. | 3.2 |
| Totales de fila | Se diferencian masa de contexto y frecuencia unigram; las probabilidades son empíricas y dependen del protocolo. | 3.2.2–3.2.3 |
| Memoria | Se calculan 40 GB decimales para una matriz FP32 de 100.000², sin reservarla; se separan valores, índices y sobrecarga. | 3.2.4 |
| Índices de ratios | Se mantiene el contexto k al comparar dos centros y se distingue esa pregunta de comparar dos contextos del mismo centro. | 3.3.1 |
| Tabla ice/steam | Se conservan los valores históricos redondeados y se calculan sus cocientes, diferenciándolos de los ratios reportados en el artículo. | 3.3.2 |
| Interpretación de ratios | Se elimina la garantía de «cancelar ruido» o «aislar significado exacto»; se explican evidencia escasa, denominadores nulos y ratios próximos a uno. | 3.3.3 |
| Exponencial | Se explican las identidades algebraicas sin convertir una puntuación no normalizada en probabilidad. Se incluyen sesgos y totales de fila. | 3.4 |
| Producto punto | Se reconoce su dependencia de normas y dirección. | 3.4.1 |
| Sesgos | Se describen como offsets aprendidos; se elimina la garantía de purificar la geometría de frecuencias. | 3.4.2 |
| Pérdida | Se utiliza una suma ponderada sobre el soporte positivo, sin factor 1/2, diferenciándola de la media por pares y de otras normalizaciones. | 3.5 |
| log(0) | Los ceros se excluyen antes de calcular log; se demuestra que multiplicar un valor no finito por cero puede dar NaN. | 3.5.2–3.5.3 |
| Parámetros coherentes | El umbral de la curva y el del entrenamiento proceden de un único `CFG`; el valor didáctico 5 se distingue del 100 utilizado en el artículo. | 3.1.3 y 3.5.3 |
| Gradientes | Se derivan vectores centrales, de contexto y ambos sesgos. Se comprueban aportes acumulados por IDs repetidos y una diferencia finita. | 3.6 |
| Resortes | Se limita la analogía a discrepancias de puntuación y se aportan contraejemplos euclídeos de la supuesta atracción/repulsión. | 3.6.2–3.6.4 |
| Peso y gradiente | Saturar h en uno no acota por sí solo el producto entre residuo y norma del contexto. | 3.6.5 |
| AdaGrad | Se explica el acumulador por coordenada y se verifica la convención de PyTorch, con epsilon fuera de la raíz. Se elimina la garantía de compensar falta de datos. | 3.7 |
| Simetría | Se condiciona a la política de conteo y se demuestra que una matriz simétrica no exige tablas idénticas. | 3.8 |
| Suma de tablas | Se presenta como elección de consulta, sin prometer eliminación de varianza ni de sobreajuste. | 3.8 |
| Animación | Incluye la verdadera época cero y el paso 200; pérdida y parámetros pertenecen al mismo estado. Ejes fijos y nombres por hover evitan lecturas engañosas. | 3.9.3–3.9.4 |
| Referencias | Se incorporan artículos originales, código oficial y documentación, además del reporte de 2025 sobre los modelos ingleses llamados 2024. | 3.10 |

## Evidencia de ejecución

Las **16 celdas de código** se ejecutaron en orden, en un espacio de nombres limpio de **IPython InteractiveShell dentro del mismo proceso**. No se utilizó un kernel Jupyter separado. El notebook guardado tiene 107 celdas, incorpora salidas reales y no contiene salidas de error. El entrenamiento y las verificaciones numéricas se ejecutaron en **CPU**, con `float64` para el modelo.

| Dato observado | Valor |
|---|---:|
| Oraciones incluidas | 6 |
| Tokens | 49 |
| Entradas del vocabulario | 24 |
| Pares ordenados positivos | 118 |
| Celdas posibles de X | 576 |
| Masa total ponderada | 123 |
| Radio | 2 |
| Dimensión | 2 |
| Épocas | 200 |
| Estados guardados, incluida época cero | 201 |
| x_max / alpha | 5 / 0,75 |
| Tasa inicial de AdaGrad | 0,05 |
| Pérdida J suma inicial | 11,2160334155 |
| Pérdida J suma final | 0,3062535976 |

La reducción mide ajuste al logaritmo de los conteos positivos del corpus pequeño. No se reporta como calidad semántica, analogías, generalización ni comparación con Word2Vec o con una GPU. El entrenamiento utiliza todos los pares positivos en un lote, una decisión distinta del procesamiento por pares del programa oficial.

### Ejemplo numérico de gradientes

Con `v=(1,0)`, `u=(0,5;1)`, `b=0,1`, `c=−0,2` y `x=4`, la puntuación es 0,4 y el objetivo es ln(4). El peso es 0,845897, el residuo −0,986294 y la pérdida 0,822869.

| Parámetro | Gradiente verificado |
|---|---|
| v | (−0,834303; −1,668607) |
| u | (−1,668607; 0) |
| b | −1,668607 |
| c | −1,668607 |

También se comprueban las cuatro tablas de un modelo con IDs repetidos y una diferencia finita independiente de una coordenada.

### Precisión de la tabla histórica

| Contexto | Cociente de probabilidades impresas | Ratio reportado en el artículo |
|---|---:|---:|
| solid | 8,636364 | 8,9 |
| gas | 0,084615 | 0,085 |
| water | 1,363636 | 1,36 |
| fashion | 0,944444 | 0,96 |

Las probabilidades publicadas están redondeadas. La entrega conserva ambas columnas para evitar atribuir a esa precisión una reconstrucción exacta de la fila de ratios. Estos números pertenecen a la tabla 1 del artículo de 2014, no a las seis oraciones del laboratorio.

### Comprobaciones adicionales

Se verifican conteos fraccionarios, límites entre oraciones, diagonal y dirección del contexto; masa de fila distinta de frecuencia unigram; diferencia entre ratios de conteos y de probabilidades; exclusión del cero antes del logaritmo; lote de tamaño uno; AdaGrad manual y estado de PyTorch; simetría sin igualdad de tablas; transformación que conserva puntuaciones y cambia cosenos; y correspondencia entre fotogramas, slider e instantáneas.

`verificacion.json` conserva los detalles numéricos, configuración, versiones y hashes del código oficial consultado. Los CSV permiten revisar ratios, residuos y contraejemplos sin ejecutar entrenamiento.

## Imágenes y portabilidad

Las 17 ilustraciones conservan sus nombres `b1.png`–`b16.png` y `b5.1.png`; se modificó el orden de lectura donde la explicación lo necesitaba. `Inventario_Figuras.md` relaciona cada nombre con su figura y contenido. Todas fueron regeneradas y revisadas con la estética oscura y la paleta de la referencia.

Las ilustraciones explican conceptos. Las fórmulas exactas están escritas como matemáticas del notebook, y las tablas y gráficas se calculan con Python. Se incluyen tres gráficos PNG de respaldo para visores estáticos: coocurrencias, ponderación y estado inicial. Los tres conservan datos calculados, no inventados por generación de imágenes.

El notebook principal incorpora las imágenes. La variante de GitHub usa rutas relativas `clase-3/archivo.png`, corrigiendo las rutas originales a `clase-2`. La carpeta debe permanecer al mismo nivel que ese notebook. No se requiere Google Drive ni descarga de datos o pesos para ejecutar el laboratorio.

El paquete incluye tres HTML con Plotly incorporado: mapa de calor, función de peso y animación. Se abren en un navegador sin un servidor ni CDN. Los visores estáticos de notebooks pueden mostrar la imagen de respaldo sin reproducir los controles interactivos. La vista estática de la animación corresponde explícitamente a la época cero.

## Archivos y versiones

| Archivo | Uso |
|---|---|
| `3_GloVe_Corregido.ipynb` | Notebook ejecutado con ilustraciones incorporadas |
| `clase-3_Imagenes_Corregidas.zip` | Las 17 ilustraciones, dentro de la carpeta clase-3 |
| `Clase_3_GloVe_Paquete_GitHub.zip` | Notebook relativo, imágenes, código, HTML, PNG, CSV, datos y registros |
| `Informe_Correcciones_GloVe.md` | Este informe |

Versiones observadas:

- torch: `2.15.0+cpu`
- numpy: `2.3.5`
- pandas: `2.2.3`
- plotly: `7.2.0`

Los rangos de `requirements.txt` son una guía de instalación y no constituyen pruebas sobre todas sus combinaciones. `requirements_graficos.txt` corresponde al script opcional de vistas estáticas; no hace falta para ejecutar el notebook. La semilla favorece la repetición en entornos comparables, sin garantizar igualdad entre todas las plataformas y versiones.
