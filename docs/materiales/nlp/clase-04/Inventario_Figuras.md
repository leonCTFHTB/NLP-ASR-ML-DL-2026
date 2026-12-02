# Inventario de ilustraciones

Se regeneraron las 20 imágenes adjuntas. Se conservan nombres de archivo y se ordenan por la explicación.

| Archivo | Figura | Contenido |
|---|---|---|
| c1.png | 4.1 | Mapa conceptual de la clase: composición, parámetros compartidos y evidencia de entrenamiento. El nombre del método y de la biblioteca es fastText; no se utiliza FastWord como sinónimo. |
| c3.png | 4.2 | La composición añade una vía de compartir parámetros. No significa que los modelos por palabra sean incapaces de aprender relaciones contextuales. |
| c2.png | 4.3 | Los fragmentos pueden solaparse y repetirse. Su utilidad se aprende mediante datos y una tarea; la semejanza de escritura no determina su interpretación. |
| c4.png | 4.4 | Las marcas representan el inicio y el final de la palabra. Los n-gramas exactos se muestran en la tabla calculada, sin atribuirles etiquetas morfológicas automáticas. |
| c5.png | 4.5 | La palabra conocida conserva una fila propia y comparte otras características. El fragmento que cubre toda la forma delimitada, cuando existe, no sustituye a esa fila léxica. |
| c6.png | 4.6 | Suma y promedio no deben alternarse sin indicarlo. A parámetros fijos cambian normas, logits y gradientes; no son la misma operación de entrenamiento. |
| a00.png | 4.7 | Ocurrencias de extracción, cadenas distintas y buckets ocupados responden preguntas diferentes. Los valores se calculan desde el corpus de la sección 4.4. |
| c13.png | 4.8 | Un número fijo de buckets limita la capacidad asignada a fragmentos, a cambio de posibles colisiones. Dos cadenas distintas pueden recibir el mismo ID. |
| c7.png | 4.9 | La entrada combina filas léxicas y de caracteres. La salida SGNS mantiene filas para palabras de contexto y pertenece a otra tabla de parámetros. |
| a1.png | 4.10 | Cada oración aporta pares centro–vecino dentro del radio elegido. La ventana recorre posiciones de una secuencia de texto, no una cuadrícula espacial. |
| a0.png | 4.11 | El softmax normaliza sobre los candidatos del vocabulario de salida. Su costo no lo vuelve universalmente inviable; depende del tamaño y de la implementación. |
| a2.png | 4.12 | Una distribución softmax y los scores binarios de SGNS responden preguntas distintas. Las sigmoides de pares de SGNS no tienen que sumar uno sobre todo el vocabulario. |
| a3.png | 4.13 | Un negativo es una muestra de la política de ruido. Puede ser una palabra relacionada o haber aparecido como contexto en otras observaciones. |
| c8.png | 4.14 | El exponente y las exclusiones forman parte del experimento. La biblioteca usa una tabla discreta de ruido; el laboratorio muestrea con las probabilidades normalizadas directamente. |
| a4.png | 4.15 | La dirección de actualización proviene de las derivadas de una pérdida. Hablar de atracción física o de distancias semánticas garantizadas excedería ese cálculo. |
| c9.png | 4.16 | La multiplicidad importa. Eliminar duplicados de una lista de características cambia el promedio y la acumulación de gradientes. |
| a5.png | 4.17 | La consulta OOV combina filas sin agregar ejemplos de uso de la palabra nueva. La existencia del vector no garantiza que esté cerca de una palabra deseada. |
| c10.png | 4.18 | Las características y la pérdida del clasificador pertenecen a la configuración supervisada. No hay que asumir que utiliza los mismos n-gramas de caracteres o el mismo objetivo que Skip-gram. |
| c11.png | 4.19 | fastText extrae características solapadas dentro de palabras; BPE aprende fusiones y produce una segmentación bajo su configuración. Ninguno garantiza obtener morfemas exactos. |
| c12.png | 4.20 | Cobertura, ajuste, cosenos y métricas de una tarea son evidencias diferentes. Las ilustraciones no reemplazan las tablas y gráficas calculadas. |