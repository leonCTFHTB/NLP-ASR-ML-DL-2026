# Clase 5 · Redes convolucionales

Material revisado el 2 de diciembre de 2026. Numeración 5.1–5.15. Incluye 17 ilustraciones nuevas y cinco gráficas calculadas.

## Abrir y ejecutar

1. Extraer este ZIP manteniendo la carpeta `clase-5/` junto al notebook.
2. Abrir `5_Redes_Convolucionales_Para_GitHub.ipynb` en Jupyter o Colab.
3. Instalar las dependencias de `requirements.txt` en el entorno del notebook y ejecutar las celdas en orden.

El laboratorio predeterminado funciona con CPU, datos sintéticos y sin descargas de datasets. Las salidas guardadas incluyen una alternativa PNG para cada figura Plotly. Los HTML de las cinco gráficas incluyen JavaScript y se pueden abrir localmente sin CDN. El notebook no instala paquetes ni monta Drive automáticamente.

Para publicar, conservar las rutas `clase-5/*.png` relativas al notebook o al HTML exportado. El paquete prepara el contenido y sus recursos; no modifica el repositorio ni la navegación del sitio.

## Contenido

| Archivo o carpeta | Uso |
|---|---|
| `5_Redes_Convolucionales_Para_GitHub.ipynb` | Clase ejecutada, imágenes con rutas relativas. |
| `clase-5/` | 17 ilustraciones conceptuales nuevas. |
| `graficos/` y los cinco HTML | Gráficas exactas y sus versiones interactivas. |
| `*.csv` | Ocho tablas de cálculos, formas, entrenamiento y confusión. |
| `datos_laboratorio.npz` | Arrays numéricos usados en las gráficas, sin objetos pickle. |
| `laboratorio_clase_5.py` | Las 20 celdas de código en orden, para IPython/Jupyter. |
| `render_static_plots.py` | Regenerar PNG desde el NPZ sin volver a entrenar. |
| `checkpoint_sintetico_state_dict.pt` | Pesos del modelo sintético elegido por validación. |
| `configuracion_checkpoint.json` | Arquitectura, orden de clases y normalización del checkpoint. |
| `Informe_Correcciones_CNN.md` | Cambios, ejemplos verificados, resultados y alcance. |
| `Inventario_Figuras.md` y `Descripciones_Imagenes.md` | Relación de figuras, propósito y matices. |
| `verificacion.json` y `versiones_verificadas.txt` | Registro de la ejecución comprobada. |

Para regenerar las gráficas estáticas: instalar `requirements_graficos.txt` y ejecutar `python render_static_plots.py` desde la carpeta del paquete. Para volver a entrenar usando el script, abrir IPython y ejecutar `%run laboratorio_clase_5.py`; el notebook ofrece el recorrido explicado.

El checkpoint contiene exclusivamente state_dict. Para reutilizarlo, definir CompactCNN desde la celda del modelo, construirlo con input_shape=(3,32,32), num_classes=3 y use_batchnorm=False, cargar mediante torch.load(..., map_location="cpu", weights_only=True), aplicar load_state_dict y model.eval(). Normalizar nuevas entradas con la media y desviación de `configuracion_checkpoint.json`; las clases son barra vertical, barra horizontal y anillo. Las ilustraciones de animales son analogías y no etiquetas de este modelo.

## Ruta opcional CIFAR-10

RUN_CIFAR=False conserva la ejecución sin red. Para activarla se necesita torchvision compatible con torch y su variante CPU/CUDA; consultar `requirements_cifar_opcional.txt`. La descarga y entrenamiento sobre CIFAR-10 no se ejecutaron en esta entrega. Los resultados guardados pertenecen exclusivamente a la tarea sintética y no son una evaluación sobre imágenes naturales.

## Validación

20 celdas ejecutadas en CPU, sin errores; 108 celdas totales. Se comprobaron correlación, canales, grupos, geometría, gradientes, pooling, logits, BatchNorm, constructor y protocolo de selección. La sección 5.15 reúne fuentes primarias y fechas. Las versiones exactas comprobadas figuran en el registro; los rangos de requirements facilitan instalación y no equivalen a validar todas sus combinaciones.
