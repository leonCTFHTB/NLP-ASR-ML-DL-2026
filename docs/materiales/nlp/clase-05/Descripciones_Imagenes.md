# Descripciones editoriales de las ilustraciones

Estas descripciones documentan el contenido corregido y sus límites; no transcriben literalmente los mensajes enviados al generador. Las imágenes anteriores y los vídeos del notebook original se descartaron.

Estilo común: ilustración didáctica con personajes e instrumentos de inspección como analogía, fondo oscuro, volúmenes suaves, texto legible y paneles separados. Paleta de referencia: fondo #10131c y #1c2233; violeta #8B5CF6 y #A79Fe3; durazno #d6a487; azul #91b9e3; dorado #d9c58f. Los diagramas exactos se reservan para fórmulas, tablas y gráficas calculadas.

## Figura 5.1 · 01_recorrido.png

La inspección representa una transformación numérica local y los informes representan mapas de características. Las tarjetas de clase son simbólicas; no son resultados del experimento de esta clase.

## Figura 5.2 · 02_mlp_cnn.png

Una capa densa conecta cada salida con toda su entrada; una convolución ordinaria comparte una transformación local. Los coeficientes pueden ser cero y el dibujo no enumera todas las conexiones de un modelo real.

## Figura 5.3 · 03_canales.png

Los planos RGB describen componentes alineadas de la misma imagen. Después de una convolución, los canales representan respuestas aprendidas y ya no se interpretan directamente como colores.

## Figura 5.4 · 04_filtro.png

Los planos de pesos se aplican a los canales correspondientes del mismo vecindario; sus aportes se suman para producir una respuesta por filtro. La condición ordinaria corresponde a groups=1.

## Figura 5.5 · 06_geometria.png

Padding añade valores de borde; stride separa ubicaciones de salida; dilatación separa muestras dentro del kernel. La ilustración distingue decisiones, sin sustituir el cálculo de dimensiones.

## Figura 5.6 · 05_pesos.png

El criterio se reutiliza espacialmente y recibe señales de aprendizaje desde todas las posiciones donde participó. No se aprende un kernel distinto para cada ventana.

## Figura 5.7 · 07_campo.png

Una operación local puede recibir características que ya contienen contexto de capas previas. La ventana del mapa actual y su alcance sobre la imagen original son preguntas diferentes.

## Figura 5.8 · 08_relu.png

La puerta representa una transformación elemento a elemento. Los negativos se anulan y los positivos pasan con su valor; las tarjetas no son probabilidades.

## Figura 5.9 · 09_pooling.png

Las bandejas representan vecindarios. Max pooling selecciona el mayor valor numérico y average pooling calcula un promedio. En la configuración con submuestreo disminuyen las posiciones disponibles.

## Figura 5.10 · 10_salida.png

Flatten reorganiza, una capa lineal produce logits y Softmax puede convertirlos en una distribución de consulta. Las tarjetas son una metáfora, no una transformación gaussiana.

## Figura 5.11 · 11_vgg.png

Las estanterías comparan una receta de organización, no capas exactas ni rendimiento. La arquitectura histórica se identifica mediante la tabla calculada.

## Figura 5.12 · 12_bn_train.png

Cada bandeja reúne valores de un canal sobre imágenes y posiciones. Escala y desplazamiento son parámetros aprendibles; no fuerzan una distribución normal.

## Figura 5.13 · 13_bn_eval.png

Con el seguimiento de estadísticas habilitado, entrenamiento utiliza el lote y actualiza buffers; evaluación consulta los guardados. Autograd se controla por separado.

## Figura 5.14 · 14_modelo.png

Las etiquetas controlan canales, geometría y parámetros. Las clases ilustradas son simbólicas y no corresponden a las figuras sintéticas del experimento.

## Figura 5.15 · 15_protocolo.png

Entrenamiento actualiza pesos, validación selecciona un checkpoint y prueba estima su desempeño bajo la distribución declarada. Las particiones cumplen funciones distintas.

## Figura 5.16 · 16_interpretar.png

El ave y sus mapas son simbólicos, no resultados del modelo. Las activaciones efectivamente calculadas aparecen debajo, sobre figuras sintéticas. Un parecido visual no identifica por sí solo la causa de una predicción.

## Figura 5.17 · 17_texto.png

La ventana de dos palabras representa vecindad en una secuencia. Los componentes del embedding son canales; no se recorren como si cada componente fuese una posición de palabra.
