# Inventario de figuras

Las 29 imágenes del ZIP fueron regeneradas; b4 reconstruye además el esquema externo de transferencia. a7 se integra como explicación de SGNS.

| Archivo | Figura | Contenido |
|---|---|---|
| b2.png | 2.1 | Mapa de la clase: del corpus a ventanas, predicciones y parámetros aprendidos. Las relaciones lingüísticas se evalúan; no se garantizan por crear vectores. |
| b4.png | 2.2 | Reutilización de una tabla preentrenada. Se reconstruye el esquema de transferencia que el original enlazaba como una imagen externa de Dive into Deep Learning. |
| a1.png | 2.3 | Catálogo con IDs desde cero y códigos de longitud tres. Los ejes representan identidades del catálogo, no atributos lingüísticos. |
| a2.png | 2.4 | El límite corresponde al coseno entre los códigos sin aprender una transformación. No significa que un sistema que recibe IDs no pueda aprender relaciones. |
| a3.png | 2.5 | El coseno describe dirección; el producto punto combina dirección y normas. Si alguna norma es cero, el coseno matemático no está definido. |
| a4.png | 2.6 | Los valores +1, 0 y −1 tienen interpretaciones geométricas. No deben traducirse automáticamente como sinónimos, ausencia de relación y antónimos. |
| a5.png | 2.7 | La búsqueda de vecinos y la analogía rey − hombre + mujer se presentan como consultas ilustrativas. No son resultados atribuidos al pequeño corpus del laboratorio. |
| a6.png | 2.8 | Skip-gram predice vecinos desde el centro; CBOW predice el centro desde una combinación de sus vecinos. Ambas tareas obtienen objetivos del propio texto. |
| b1.png | 2.9 | Cada tabla contiene una fila por entrada léxica y d componentes por fila. Sus valores son parámetros diferentes. |
| a8.png | 2.10 | Con m = 2, loves dispone de cuatro posiciones de contexto; his dispone de tres en esta oración. El centro es aquí una referencia de la ventana: en Skip-gram será entrada y en CBOW, objetivo. |
| b3.png | 2.11 | Contrato de Skip-gram con softmax completo: un ID central selecciona una fila de entrada y produce un logit por candidato de salida. |
| a9.png | 2.12 | La independencia condicional es una suposición para factorizar el objetivo del modelo. No describe una independencia real entre todas las palabras del lenguaje. |
| a10.png | 2.13 | Cada ventana produce pares observados. En el ejemplo, loves se relaciona por separado con the, man, his y son como objetivos de contexto. |
| a11.png | 2.14 | Factorización de los vecinos condicionados en el centro. Las probabilidades pertenecen al modelo entrenable, no a una certeza sobre cómo se produjo una oración real. |
| a12.png | 2.15 | Ejemplo con logits 1, 0 y −1. El candidato objetivo es el índice 1, aunque el modelo inicialmente da mayor probabilidad al índice 0. |
| a13.png | 2.16 | A igual ángulo, las normas pueden modificar el producto punto. No basta con decir que una palabra obtiene un logit alto porque sus vectores son paralelos. |
| a14.png | 2.17 | El denominador incluye a todos los candidatos, también al objetivo. Se suman exponenciales de logits, no logits sin transformar. |
| a15.png | 2.18 | Las ventanas aportan pares al objetivo. La pérdida media reporta una escala por ejemplo y no una probabilidad conjunta del documento. |
| a16.png | 2.19 | La pérdida es la log-probabilidad negativa. Mantener esa convención evita invertir el sentido de la actualización. |
| a17.png | 2.20 | Si derivamos log p hacemos ascenso; si derivamos −log p hacemos descenso. PyTorch recibe y diferencia la pérdida definida en el código. |
| a18.png | 2.21 | La analogía de una corrección entre lo esperado y lo observado describe una dirección algebraica. No representa una fuerza física ni garantiza reducir una distancia euclídea. |
| a7.png | 2.22 | El corpus aporta los pares positivos. Los candidatos de ruido consultan la tabla de salida y no se interpretan como palabras semánticamente opuestas. |
| c1.png | 2.23 | CBOW utiliza los vecinos como entrada y estima una distribución sobre la palabra central. No presupone que el contexto determine una respuesta única. |
| c2.png | 2.24 | Comparación de las funciones de entrada y objetivo. Las dos arquitecturas mantienen tablas de entrada y salida, aunque centro y contexto intercambien sus papeles predictivos. |
| c3.png | 2.25 | En los bordes, k_t puede ser menor que 2m. El denominador debe corresponder a las posiciones válidas que realmente entraron al promedio. |
| c4.png | 2.26 | Ejemplo elegido a mano: (1,0) y (0,2) suman (1,2); su promedio es (0.5,1). No se le atribuye una interpretación semántica a ese punto. |
| c5.png | 2.27 | El contexto combinado puntúa todas las filas candidatas de salida. Un logit sigue siendo un producto punto, con dependencia de dirección y normas. |
| c6.png | 2.28 | La pérdida corresponde al centro observado en cada ventana. La media se calcula sobre los ejemplos, y no garantiza probabilidad uno para todos los objetivos. |
| c7.png | 2.29 | El gradiente del promedio se reparte por posición válida. Para efectuar descenso se resta el gradiente de la pérdida, no el de la log-probabilidad. |
| c8.png | 2.30 | La comparación debe distinguir datos, objetivo y evaluación. Las animaciones muestran parámetros de una ejecución, no certificaciones de relaciones lingüísticas. |