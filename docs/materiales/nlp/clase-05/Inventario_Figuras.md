# Inventario de ilustraciones nuevas

Las 17 ilustraciones se generaron desde descripciones corregidas, sin reutilizar los medios del notebook original.

| Archivo | Figura | Descripción |
|---|---|---|
| 01_recorrido.png | 5.1 | La inspección representa una transformación numérica local y los informes representan mapas de características. Las tarjetas de clase son simbólicas; no son resultados del experimento de esta clase. |
| 02_mlp_cnn.png | 5.2 | Una capa densa conecta cada salida con toda su entrada; una convolución ordinaria comparte una transformación local. Los coeficientes pueden ser cero y el dibujo no enumera todas las conexiones de un modelo real. |
| 03_canales.png | 5.3 | Los planos RGB describen componentes alineadas de la misma imagen. Después de una convolución, los canales representan respuestas aprendidas y ya no se interpretan directamente como colores. |
| 04_filtro.png | 5.4 | Los planos de pesos se aplican a los canales correspondientes del mismo vecindario; sus aportes se suman para producir una respuesta por filtro. La condición ordinaria corresponde a groups=1. |
| 06_geometria.png | 5.5 | Padding añade valores de borde; stride separa ubicaciones de salida; dilatación separa muestras dentro del kernel. La ilustración distingue decisiones, sin sustituir el cálculo de dimensiones. |
| 05_pesos.png | 5.6 | El criterio se reutiliza espacialmente y recibe señales de aprendizaje desde todas las posiciones donde participó. No se aprende un kernel distinto para cada ventana. |
| 07_campo.png | 5.7 | Una operación local puede recibir características que ya contienen contexto de capas previas. La ventana del mapa actual y su alcance sobre la imagen original son preguntas diferentes. |
| 08_relu.png | 5.8 | La puerta representa una transformación elemento a elemento. Los negativos se anulan y los positivos pasan con su valor; las tarjetas no son probabilidades. |
| 09_pooling.png | 5.9 | Las bandejas representan vecindarios. Max pooling selecciona el mayor valor numérico y average pooling calcula un promedio. En la configuración con submuestreo disminuyen las posiciones disponibles. |
| 10_salida.png | 5.10 | Flatten reorganiza, una capa lineal produce logits y Softmax puede convertirlos en una distribución de consulta. Las tarjetas son una metáfora, no una transformación gaussiana. |
| 11_vgg.png | 5.11 | Las estanterías comparan una receta de organización, no capas exactas ni rendimiento. La arquitectura histórica se identifica mediante la tabla calculada. |
| 12_bn_train.png | 5.12 | Cada bandeja reúne valores de un canal sobre imágenes y posiciones. Escala y desplazamiento son parámetros aprendibles; no fuerzan una distribución normal. |
| 13_bn_eval.png | 5.13 | Con el seguimiento de estadísticas habilitado, entrenamiento utiliza el lote y actualiza buffers; evaluación consulta los guardados. Autograd se controla por separado. |
| 14_modelo.png | 5.14 | Las etiquetas controlan canales, geometría y parámetros. Las clases ilustradas son simbólicas y no corresponden a las figuras sintéticas del experimento. |
| 15_protocolo.png | 5.15 | Entrenamiento actualiza pesos, validación selecciona un checkpoint y prueba estima su desempeño bajo la distribución declarada. Las particiones cumplen funciones distintas. |
| 16_interpretar.png | 5.16 | El ave y sus mapas son simbólicos, no resultados del modelo. Las activaciones efectivamente calculadas aparecen debajo, sobre figuras sintéticas. Un parecido visual no identifica por sí solo la causa de una predicción. |
| 17_texto.png | 5.17 | La ventana de dos palabras representa vecindad en una secuencia. Los componentes del embedding son canales; no se recorren como si cada componente fuese una posición de palabra. |