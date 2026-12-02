# Inventario de figuras corregidas

| Archivo | Figura | Contenido |
|---|---|---|
| z1.png | 1.1 | Del texto a una representación numérica. Los IDs 2, 5 y 8 pertenecen a un catálogo ilustrativo; los IDs del tokenizador entrenado se muestran al ejecutar el laboratorio. |
| z2.png | 1.2 | Distintas unidades para un mismo texto. La división ga · to es ilustrativa, no la salida atribuida a un tokenizador preentrenado. Los bytes C3 A1 corresponden a á en UTF-8. |
| z3.png | 1.3 | NFC y una transformación agresiva producen resultados diferentes. Al quitar todas las marcas Mn también se pierde la marca que distingue ñ de n. |
| z4.png | 1.4 | Clasificación según N(s) = NFC(s).lower(). La tilde de gató se conserva; esa cadena no pertenece a la misma clase que gato bajo esta política. |
| z5.png | 1.5 | La segmentación, la indexación y el lookup cumplen funciones distintas. M cuenta tokens de la secuencia; |V| cuenta entradas del catálogo; d cuenta componentes de cada vector. |
| z6.png | 1.6 | El vocabulario y la longitud de secuencia representan costos diferentes. La balanza es una analogía del compromiso de diseño, no un objetivo matemático que BPE resuelva globalmente. |
| z7.png | 1.7 | El alfabeto de caracteres y los tokens especiales son decisiones separadas. Un alfabeto completo de bytes ofrece una cobertura distinta del alfabeto observado de caracteres. |
| z8.png | 1.8 | Conteo exacto en aaab repetida dos veces: (a,a) aparece cuatro veces y (a,b), dos. Los enlaces 1–2 y 2–3 comparten una posición. |
| z9.png | 1.9 | La primera selección favorece (a,a), con frecuencia 4 frente a 2. La frecuencia mide apariciones adyacentes, no semejanza de significado. |
| z10.png | 1.10 | Contar y reemplazar son operaciones distintas. Una fusión cambia qué símbolos quedan adyacentes en la siguiente iteración. |
| z11.png | 1.11 | Traza del algoritmo didáctico. Después de la primera fusión empatan (a,b) y (aa,a); el orden lexicográfico elige (a,b). |
| z12.png | 1.12 | La entrada aab utiliza reglas ya aprendidas. La cobertura de símbolos y el orden de fusión son cuestiones diferentes. |
| z13.png | 1.13 | Compartir una subpalabra no obliga a que dos palabras completas tengan la misma representación. La segmentación univers · o / univers · idad es ilustrativa. |
| z14.png | 1.14 | Mapa de decisiones del preprocesamiento. Recupera una imagen presente en el ZIP original que no estaba insertada en el notebook. |
| z15.png | 1.15 | Stemming y lematización se comparan por propósito y mecanismo. La velocidad y la exactitud requieren medir una implementación en datos concretos. |
| z16.png | 1.16 | Una reducción excesiva puede unir formas que la tarea necesita distinguir. El contexto de la secuencia todavía puede aportar información adicional. |
| z17.png | 1.17 | d cuenta componentes de cada vector. La figura usa cuatro valores ilustrativos; el laboratorio principal utiliza d = 16. |
| z18.png | 1.18 | Aumentar filas y aumentar columnas son modificaciones diferentes. El número de parámetros de una tabla densa es |V| × d. |
| z19.png | 1.19 | Incluso en una recta pueden ubicarse muchos valores distintos. La capacidad para representar relaciones útiles es otra pregunta. |
| z20.png | 1.20 | Más dimensiones aumentan parámetros y costo de almacenamiento. La calidad obtenida se comprueba mediante entrenamiento y validación. |
| z21.png | 1.21 | Un mismo token puede consultar la misma fila inicial y producir representaciones contextuales distintas después de procesar su secuencia. |
| z22.png | 1.22 | Los cálculos corresponden únicamente a los datos de pesos FP32 de una tabla densa. MB utiliza 10⁶ bytes; MiB utiliza 2²⁰ bytes. |
| z23.png | 1.23 | Se propone comparar candidatos, no declarar un ganador sin entrenarlo. Los valores 16, 32 y 64 ilustran un conjunto de prueba. |
| z24.png | 1.24 | La alineación puede ayudar a determinadas operaciones. No convierte cualquier dimensión potencia de dos en una elección óptima para el sistema completo. |
| z25.png | 1.25 | La decisión cambia entre una demostración, un modelo desde cero y un modelo preentrenado. El criterio debe documentarse junto con sus restricciones. |