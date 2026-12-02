# Revisión de la clase 1: fundamentos del NLP

Fecha: 1 de diciembre de 2026.

Se revisaron el notebook `1_Introducción_NLP_Bases.ipynb` y las 25 imágenes del archivo `clase-1.zip`. Los notebooks de YOLO26 y Whisper se utilizaron exclusivamente como referencias de redacción. No se modificaron.

La versión corregida contiene 115 celdas, 10 de código y 25 figuras regeneradas. Organiza la explicación en ocho secciones y utiliza los colores indicados para títulos y destacados. Las figuras siguen la referencia visual de fondo oscuro, paneles, flechas y analogías con su alcance explícito.

## Correcciones conceptuales

| Tema | Problema encontrado | Tratamiento aplicado |
|---|---|---|
| Texto y tokenización | Se describía el texto como continuo y se afirmaba que los caracteres perdían la estructura lingüística | Se distingue la secuencia discreta de texto de sus unidades de representación; los modelos de caracteres pueden aprender estructura |
| Notación | Longitud M fija y restricción general de spans sin un contrato específico | Se utiliza una salida en V* de longitud variable y se explican offsets y tokens especiales |
| Normalización | Mayúsculas, tildes y símbolos se trataban como ruido eliminable | Se separa NFC de transformaciones con pérdida y se conservan tildes y ñ por defecto |
| Equivalencia | Se identificaba igualdad normalizada con identidad semántica y se invocaba un endomorfismo sin estructura | Se define la relación por igualdad de salidas y se conserva el conjunto cociente con su interpretación correcta |
| Geometría | Se afirmaba que entradas distintas obligaban a vectores ortogonales | Se distingue one-hot de embeddings densos y se elimina esa garantía incorrecta |
| BPE | Se describía como estocástico y su inferencia como búsqueda del prefijo más largo | Se documentan desempates, reglas ordenadas y un contraejemplo ejecutable |
| Conteo y fusión | No se distinguían pares solapados y reemplazos sin solapamiento | Se incorpora el corpus aaab × 2 con la misma traza en texto, figuras y código |
| Cobertura | BPE y fastText se confundían y se prometía resolver cualquier OOV | Se distinguen BPE de caracteres, BPE de bytes y los n-gramas de fastText |
| Stemming y lematización | Se garantizaban lemas correctos y pérdida total de discriminación por colisiones | Se explican predicciones, variantes de implementación y papel del contexto |
| Dimensión d | Se imponían rangos, colisiones inevitables y fórmulas universales | Se separan parámetros, capacidad y evaluación; las heurísticas se ubican en su contexto |
| Hardware | Se presentaban potencias de dos como condición general y se desaconsejaba d = 300 | Se distingue lookup de GEMM y se remite a mediciones y contratos específicos |
| Memoria | Se mezclaba el tamaño de los pesos con el costo total del entrenamiento | Se calculan bytes, MB y MiB; se explicitan componentes no incluidos |
| Gráficos | Las coordenadas se describían como características lingüísticas y la superficie como espacio semántico | Se muestran valores iniciales sin entrenamiento y se define con precisión cada eje |

## Correcciones del código

La normalización ahora es configurable y no elimina por defecto diacríticos, puntuación o caracteres fuera de ASCII. La comparación entre stemming y lematización utiliza los mismos tokens de spaCy y verifica sus offsets, evitando columnas desalineadas de dos tokenizadores diferentes.

El laboratorio añade un BPE pequeño e inspeccionable y compara dos configuraciones reales de Hugging Face Tokenizers. Los IDs, el tamaño del vocabulario y la longitud de la secuencia se obtienen de la ejecución, en lugar de fijarse desde una salida anterior. El ID de padding también se consulta en el catálogo.

La tabla de embeddings utiliza el tamaño real del vocabulario. Se agrega un ejemplo numérico fijo, con los IDs 2, 5 y 8, que permite comprobar el lookup y la acumulación del gradiente. La superficie 3D utiliza sus argumentos y no variables globales; ambas visualizaciones validan forma, etiquetas y valores finitos, y usan escalas ajustadas a los datos.

## Ejecución y evidencia

Las 10 celdas de código se ejecutaron consecutivamente en CPU, mediante IPython en un único espacio de nombres limpio. El archivo entregado conserva los resultados de esa ejecución. La ejecución tradicional mediante un kernel Jupyter separado no pudo iniciarse porque el entorno bloqueó la apertura de sus sockets; se utilizó la ejecución en proceso para verificar el código y capturar sus salidas, sin saltar celdas.

| Comprobación | Resultado |
|---|---|
| NFC, conservación de año/ano y sí/si, pérdida al quitar marcas | Aprobada |
| Pares (a,a) = 4 y (a,b) = 2 en aaab × 2 | Aprobada |
| Tres fusiones didácticas y aplicación a aab | Aprobada |
| Contraejemplo BPE frente a prefijo más largo | Aprobada |
| Reconstrucción de las 63 cadenas de {a,b} de longitud 0 a 5 | Aprobada |
| Rechazo de símbolos no cubiertos por el BPE mínimo | Aprobada |
| Entrada con ü y emoji: reconstrucción con ByteLevel | Aprobada |
| Alineación de tokens lingüísticos con offsets | Aprobada |
| IDs dentro del rango y salida de forma (M,d) | Aprobada |
| Lookup igual a selección de filas y repetición del mismo ID | Aprobada |
| Gradiente exacto de la tabla numérica | Aprobada |
| Memoria de pesos y conversión MB/MiB | Aprobada |
| Funciones gráficas con otra matriz y otras etiquetas | Aprobada |

En la ejecución de referencia, el BPE de caracteres solicitó un vocabulario de 100 entradas, construyó 42 y produjo 9 tokens para «El gato corre en el jardín». La tabla de embeddings tuvo forma (42,16) y la salida (9,16). El tamaño de sus datos FP32 fue 2688 bytes. Las equivalencias de memoria grandes fueron 60 MB ≈ 57,22 MiB y 819,2 MB = 781,25 MiB.

Las versiones observadas y los grupos de comprobaciones se conservan en `verificacion.json` y `versiones_verificadas.txt`. No se entrenó un modelo semántico, no se compararon dimensiones mediante métricas de validación y no se midió rendimiento en GPU.

## Imágenes y correspondencia

Se regeneraron z1.png a z25.png conservando sus nombres para facilitar el reemplazo. z14.png, presente en el ZIP de entrada pero ausente en el notebook, ahora se integra como mapa de decisiones. Las 25 figuras tienen leyendas correlativas 1.1 a 1.25. Tras la inspección se corrigieron dos detalles de las nuevas figuras: un token se asocia con un único ID en z2 y |V| cuenta entradas únicas en z22.

`Inventario_Figuras.md` identifica el contenido de cada archivo y `Prompts_Figuras.md` registra las especificaciones de regeneración. Se mantuvieron separados los ejemplos ilustrativos y los resultados efectivamente observados.

## Archivos de entrega

| Archivo | Uso |
|---|---|
| 1_Introduccion_NLP_Bases_Corregido.ipynb | Notebook con las 25 imágenes incorporadas y salidas ejecutadas; no requiere Drive para leer las figuras |
| clase-1_Imagenes_Corregidas.zip | Las 25 imágenes PNG en la carpeta clase-1 |
| Clase_1_Paquete_GitHub.zip | Notebook con rutas relativas, carpeta clase-1, código y documentación de la revisión |

El paquete para GitHub contiene `1_Introduccion_NLP_Bases_Para_GitHub.ipynb`, que debe permanecer junto a la carpeta `clase-1`. Es una variante del mismo contenido, con referencias relativas a las imágenes. No se modificó ni publicó el sitio web.
