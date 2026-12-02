# Revisión de la clase 2: Word2Vec

Fecha: 1 de diciembre de 2026.

Se corrigió el notebook «1 - Introducción al NLP - Parte 1 - Word2Vec.ipynb» y se regeneraron las 29 imágenes de `clase-2.zip`. Se añadió una figura propia que reconstruye el esquema externo de transferencia: la entrega contiene 30 figuras. Los materiales de YOLO26 y Whisper se utilizaron como referencias de estilo.

## Organización y redacción

El título comienza en **2.**; las secciones siguen **2.1–2.10**, con subsecciones coherentes, y las figuras **2.1–2.30**. La explicación progresa desde la intuición hasta el contrato de datos, las ecuaciones, un ejemplo numérico y su comprobación. Se mantuvieron la paleta y el estilo de títulos del material de referencia; las ilustraciones utilizan fondo azul oscuro, paneles, fichas y la analogía del inspector.

## Correcciones conceptuales y de código

| Tema | Corrección | Dónde revisarla |
|---|---|---|
| One-hot | Distingue identidades; ortogonalidad no implica independencia estadística ni impide aprender una transformación. | 2.2.1 |
| Coseno | Se diferencia del producto punto, se trata el vector cero y se elimina la equivalencia automática entre coseno negativo y antonimia. | 2.2.2–2.2.4 |
| Analogías | Las consultas ilustrativas se distinguen de los resultados realmente obtenidos en el corpus pequeño. | 2.3.1 |
| Tablas | `E_in` y `E_out` tienen parámetros y funciones diferentes en ambas arquitecturas. Las animaciones y vecinos inspeccionan explícitamente `E_in`. | 2.3.2 |
| Ventanas | Radio, bordes, repeticiones por posición, separación de oraciones y variante dinámica. El orden del vocabulario es estable. | 2.3.3 |
| Objetivo Skip-gram | Se aclara la factorización condicional y el objetivo compuesto, sin presentarlo como probabilidad normalizada del documento. | 2.4.1–2.4.3 |
| Softmax | El numerador es una exponencial del producto punto; el denominador incluye todos los candidatos. `CrossEntropyLoss` recibe logits. | 2.4.2–2.4.5 |
| Signo del gradiente | Se diferencia ascenso de `log p` y descenso de `−log p`. Se verifican gradientes de entrada y salida con autograd y diferencia finita. | 2.4.4–2.4.5 |
| Geometría | Se explica por qué ajustar puntuaciones no garantiza una distancia, sinonimia o geometría única; hay un contraejemplo numérico que conserva logits y cambia cosenos. | 2.5.3 |
| Animaciones | Incluyen la verdadera época cero y el estado final. Pesos, pérdida y cosenos corresponden al mismo estado; los ejes se mantienen fijos. | 2.5.2 y 2.8.2 |
| SGNS | Se usa un objetivo binario estable con `logsigmoid`, distribución de ruido proporcional a frecuencia^0,75 y contratos que también funcionan con B=1 y K=1. | 2.6.1–2.6.3 |
| Negativos | Una palabra utilizada solo como negativa actualiza su fila de salida en ese lote. No se atribuye a su fila de entrada un movimiento inexistente. | 2.6.3 |
| Corpus real | Se reemplaza el entrenamiento con pocos pares manuales por pares obtenidos de ventanas de CESS-ESP. El vocabulario se construye solo con entrenamiento; hay reserva por archivos y checksum del recurso. | 2.6.4–2.6.6 |
| Evaluación SGNS | Se evalúan pares y negativos fijos para observar el cambio de parámetros. La medida sigue siendo de entrenamiento. | 2.6.5 |
| CBOW | Se divide por la cantidad real de posiciones válidas, se trata padding con máscara y se rechaza el contexto vacío. | 2.7.2 y 2.8.1 |
| Derivadas CBOW | Se aplica la regla de la cadena con divisor k; las posiciones con el mismo ID acumulan su gradiente. | 2.7.4–2.7.5 |
| Normalización | NFC se aplica antes de filtrar tokens alfabéticos; se comprueba una palabra con acento descompuesto. Se conservan tildes y ñ y se documentan las exclusiones. | 2.6.4 |
| Referencias | Ocho entradas por concepto: trabajos originales, investigación sobre antonimia, D2L y documentación de PyTorch, Plotly y NLTK. | 2.10 |

## Ejecución comprobada

Se ejecutaron las **15 celdas de código en orden**, en un espacio de nombres limpio de IPython InteractiveShell, dentro del mismo proceso. No se utilizó un kernel Jupyter separado. El notebook guardado incluye las salidas obtenidas y no contiene salidas de error. El dispositivo observado fue **CPU**.

| Experimento | Pérdida inicial | Pérdida final | Alcance |
|---|---:|---:|---|
| Skip-gram con softmax | 2,087601 | 0,882534 | 16 pares de una oración, dimensión 2, 180 épocas |
| CBOW con softmax | 2,098860 | 0,027482 | 9 ventanas de una oración, dimensión 2, 180 épocas |
| SGNS en CESS-ESP | 4,158883 | 2,476757 | Pares y negativos fijos de entrenamiento para el reporte, dimensión 32, 3 épocas |

Las pérdidas corresponden a objetivos y ejemplos diferentes. Su reducción comprueba el funcionamiento de estos entrenamientos; no establece un ganador semántico ni mide generalización.

### Ejemplos numéricos

En Skip-gram, con `v=(1,0)`, filas de salida `(1,0), (0,1), (−1,0)` y objetivo 1, las probabilidades son aproximadamente `(0,665241; 0,244728; 0,090031)`, la pérdida es **1,407606** y el gradiente en la entrada es **(0,575210; −0,755272)**. Un paso de SGD de tamaño 0,1 deja **(0,942479; 0,075527)**.

En CBOW, el promedio de `(1,0)` y `(0,2)` es **(0,5; 1)**. Con la misma tabla de salida y objetivo 1, la probabilidad del objetivo es **0,546549**, la pérdida **0,604131** y el gradiente por posición **(0,104774; −0,226725)**. Ambos ejemplos se contrastan con autograd.

### Datos reales observados

Se seleccionaron 25 archivos de entrenamiento y 5 de reserva, con límites de 250 y 50 oraciones respectivamente. Esos archivos aportaron realmente **194 y 49 oraciones**, por lo que no se fuerza que se alcancen los límites.

| Dato observado | Valor |
|---|---:|
| Tokens filtrados de entrenamiento | 5567 |
| Entradas del vocabulario, incluido UNK | 622 |
| Pares de entrenamiento utilizados | 9785 |
| IDs observados como centro | 621 |
| Tasa OOV en la reserva | 37.30% |

La reserva se utiliza para inspeccionar cobertura OOV; no se ajustan hiperparámetros ni se reporta una evaluación semántica sobre ella. El tiempo guardado en `verificacion.json` mide únicamente el entrenamiento de esta pequeña muestra en este entorno. No es un benchmark CPU/GPU.

El archivo CESS-ESP se descarga de la URL oficial fija del repositorio de datos de NLTK y se valida antes de utilizarlo. SHA-256:

`ae5b12898039e51911ae16d25c4822cb92adcfc034a2e12b57676d21d3c94884`

### Versiones observadas

- torch: `2.15.0+cpu`
- numpy: `2.3.5`
- pandas: `2.2.3`
- plotly: `7.2.0`
- nltk: `3.10.4`

Las comprobaciones incluyen geometría, límites de ventanas, signos y gradientes, formas SGNS, distribución de ruido, corpus real, gradientes repetidos, padding, invariancia al orden y equivalencia con BCE con logits. Las salidas numéricas completas están en el notebook; los conteos y el registro estructurado están en `verificacion.json`.

## Figuras y portabilidad

Los nombres `a1.png`–`a18.png`, `b1.png`–`b3.png` y `c1.png`–`c8.png` se conservan para las 29 imágenes regeneradas. `a7.png`, que no estaba integrado en la secuencia original, explica ahora SGNS. Se añade `b4.png` para sustituir la dependencia del esquema externo de D2L. `Inventario_Figuras.md` relaciona cada archivo con su número y contenido.

Se inspeccionaron las ilustraciones y se corrigieron además símbolos de producto, productos punto, etiquetas de centro, signos y representaciones de softmax como distribución discreta. Los ejemplos exactos también se expresan como ecuaciones y código ejecutable junto a las imágenes.

El notebook principal incorpora las figuras. La variante para GitHub usa `clase-2/archivo.png`; debe permanecer al mismo nivel que esa carpeta. Se eliminaron las dependencias de Drive y las rutas erróneas a `clase-1`. Las animaciones se entregan también como HTML con Plotly incorporado: pueden abrirse en un navegador sin un servidor ni CDN. En un visor estático de `.ipynb` los controles pueden no ejecutarse; los HTML permiten revisarlos por separado.

## Archivos de entrega

| Archivo | Uso |
|---|---|
| `2_Word2Vec_Corregido.ipynb` | Notebook ejecutado con las 30 figuras incorporadas |
| `clase-2_Imagenes_Corregidas.zip` | Carpeta `clase-2` con las 30 imágenes |
| `Clase_2_Word2Vec_Paquete_GitHub.zip` | Notebook con rutas relativas, figuras, animaciones HTML, código, dependencias y registros |
| `Informe_Correcciones_Word2Vec.md` | Este informe |

Las versiones declaradas como observadas corresponden al entorno de verificación. Los rangos de `requirements.txt` son una guía de instalación; no representan pruebas sobre todas sus combinaciones. Para repetir exactamente los números se deben considerar también plataforma y dispositivo. El corpus no se redistribuye en el paquete: la primera ejecución del bloque real necesita descargar el recurso verificado.
