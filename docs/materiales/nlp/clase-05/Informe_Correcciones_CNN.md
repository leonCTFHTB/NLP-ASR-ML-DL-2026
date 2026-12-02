# Informe de correcciones · Clase 5: redes convolucionales

Revisión final: 2 de diciembre de 2026. Fuentes consultadas: 1 de diciembre de 2026.

Se revisó `1.2. Redes Convolucionales - V2.ipynb` y se produjo una clase de 108 celdas, con 20 celdas de código ejecutadas. La numeración comienza en 5.; las secciones van de 5.1 a 5.15 y las ilustraciones de 5.1 a 5.17. Los notebooks de YOLO26 y Whisper se utilizaron únicamente como referencias de estilo.

## Redacción y conceptos

Se reorganizó el recorrido para conectar intuición, ecuación, ejemplo, ejecución y alcance de la conclusión. Se conservaron el fondo oscuro y los acentos violeta, durazno, azul y dorado de la referencia. Se eliminaron los vídeos y las imágenes anteriores.

| Tema | Corrección incorporada |
|---|---|
| Entrada | NCHW como forma lógica; permutar HWC a CHW no equivale a usar reshape. Se distingue channels_last como disposición física. |
| Operación | Conv2d aplica correlación cruzada; un filtro ordinario suma aportes de todos los canales. Se muestran grupos y depthwise como casos con conectividad distinta. |
| Parámetros | Se cuentan pesos y sesgos; se evita comparar salidas densas y convolucionales como si fuesen equivalentes. |
| Geometría | Fórmula con piso, stride, padding y dilatación; caso par con relleno asimétrico. |
| Aprendizaje | Los pesos se comparten entre posiciones y acumulan gradientes de todas ellas. Se verifica con una diferencia finita. |
| Campo receptivo | Se separan ventana actual, alcance sobre la entrada y salto entre respuestas. Se delimita el cálculo local cuando interviene BatchNorm. |
| ReLU | Operación elemento a elemento; no se interpreta como probabilidad ni se promete que resuelva todo problema de gradientes. |
| Pooling | Se calculan máximo y promedio; se muestra pérdida de información y sensibilidad al desplazamiento entre ventanas. No se atribuye invariancia general a traslaciones. |
| Clasificación | Flatten reorganiza; Linear devuelve logits; CrossEntropyLoss recibe los logits. Softmax queda para consultar probabilidades. |
| VGG | VGG-16 histórica: 13 convoluciones y 3 capas densas, 138357544 parámetros en su configuración de 1000 clases. La red docente tiene 6 convoluciones y 2 capas densas. |
| BatchNorm | Estadísticas por canal sobre N,H,W; varianza de forward y varianza del buffer diferenciadas; gamma y beta aprendibles. No fuerza una distribución gaussiana. |
| Modos | eval() cambia el comportamiento de módulos; no_grad() controla autograd. Se prueban por separado y se contempla track_running_stats=False. |
| Constructor | input_shape configura canales y tamaño de la cabeza; se verifican entradas rectangulares y de un canal. |
| Evaluación | Normalización estimada solo con entrenamiento; validación selecciona checkpoint; prueba se reserva para el modelo seleccionado. Las pérdidas ponderan el tamaño real de cada lote. |
| NLP | Embeddings B,L,D se permutan a B,D,L para Conv1d; se distingue dimensión del embedding de posición del token. |

## Comprobaciones numéricas

- Correlación cruzada: primera salida 8,5; al invertir el kernel resulta 6,5.
- RGB a dos mapas, kernel 3×3, con sesgo: 56 parámetros.
- Gradiente de pesos: [[12,16],[24,28]]; gradiente del sesgo: 4. Diferencia finita para el primer peso: 11,9999999981.
- Max pooling: `[[9,8],[7,6]]`; average pooling: `[[4.25,3.5],[2.5,3.75]]` (notación Python).
- Logits [2,1,-1]: CrossEntropy correcta 0,3490122168; aplicar Softmax previamente produce otra pérdida, 0,7663178006.
- BatchNorm: error máximo entre cálculo manual y PyTorch 4,44×10⁻¹⁶.
- Modelo de diez clases: 669354 parámetros. Variante de tres clases ejecutada: 665763.

## Ejecución y alcance

Las 20 celdas se ejecutaron consecutivamente mediante IPython InteractiveShell, en proceso y en un espacio de nombres limpio, sobre CPU. Se registraron cero salidas de error. Las cuentas pequeñas usan float64 y el entrenamiento float32. Las aserciones comprueban valores, formas, derivadas, buffers, modos y protocolo.

El laboratorio principal genera 240 imágenes de entrenamiento, 60 de validación y 60 de prueba: barras verticales, horizontales y anillos. Usa SGD, tasa 0,01, momentum 0,9, lotes de 32 y diez épocas. El último lote de entrenamiento contiene 16 ejemplos.

Se seleccionó la época 6 por pérdida de validación. En ese estado: pérdida sobre entrenamiento 0,0000012214 y validación 0,0000016272. La pérdida de entrenamiento al final de la época 10 fue 0,0000134626; pertenece a otro estado y no se confunde con el checkpoint restaurado.

La prueba sintética obtuvo pérdida 0,0000482799 y 60 aciertos sobre 60 imágenes. La matriz tiene 20 aciertos por clase y ningún error. Este resultado describe solo esta generación y partición; no mide rendimiento sobre CIFAR-10 ni imágenes naturales.

La celda de CIFAR-10 define una ruta opcional con modelo y métricas independientes. Su entrenamiento y descarga no se ejecutaron: RUN_CIFAR=False. El ejemplo textual comprueba formas; no entrena un modelo de NLP. No se hizo una comparación experimental entre modelos con y sin BatchNorm ni entre CPU y GPU.

## Material visual y archivos

Se incluyen 17 ilustraciones nuevas de analogías, con límites explícitos en sus epígrafes. Las cifras y formas exactas se verifican fuera de las ilustraciones. Las cinco gráficas calculadas muestran correlación, pooling, ejemplos sintéticos, historia de entrenamiento y activaciones reales. Se exportan en PNG y HTML interactivo autónomo, sin CDN.

El notebook principal lleva las 17 ilustraciones embebidas y vistas PNG de las cinco gráficas, además de las salidas interactivas. El paquete GitHub contiene una versión con rutas relativas, todas las imágenes, las gráficas, ocho tablas CSV, arrays NPZ, checkpoint de pesos, su configuración y código auxiliar. Se conservan nombres de archivo sin espacios.

`Inventario_Figuras.md` vincula numeración y archivos; `Descripciones_Imagenes.md` documenta el propósito y los límites de cada ilustración. No presenta esas descripciones como una transcripción literal de los mensajes del generador.

## Referencias y reproducibilidad

La sección 5.15 reúne 14 entradas de fuentes primarias: documentación de PyTorch, artículos originales de VGG, BatchNorm y CNN para clasificación de oraciones, aritmética convolucional, campos receptivos y fuentes oficiales de CIFAR-10. Las referencias aparecen también junto a las afirmaciones relevantes.

Entorno comprobado: torch 2.15.0+cpu, torchvision 0.29.2+cpu, NumPy 2.3.5, pandas 2.2.3 y Plotly 7.2.0. `verificacion.json` registra versiones, configuración, semillas, resultados, aserciones y SHA-256 del notebook original. Las semillas no garantizan igualdad exacta entre versiones o dispositivos.
