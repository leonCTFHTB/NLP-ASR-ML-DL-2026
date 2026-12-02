# Clase 1: fundamentos del NLP

## Abrir y ejecutar

El notebook `1_Introduccion_NLP_Bases_Para_GitHub.ipynb` utiliza imágenes relativas. Mantenerlo junto a la carpeta `clase-1/`, con sus 25 archivos z1.png a z25.png. La descarga individual `1_Introduccion_NLP_Bases_Corregido.ipynb` contiene esas figuras incorporadas y no necesita archivos externos para mostrarlas.

Los ejemplos funcionan en CPU. Instalar primero las dependencias de `requirements.txt` en un entorno Python 3.12. Si ya se utiliza el PyTorch de Colab, no es necesario sustituirlo. Para una instalación nueva, elegir la variante de PyTorch apropiada en [las instrucciones oficiales](https://pytorch.org/get-started/locally/).

Después instalar el modelo lingüístico:

```bash
python -m spacy download es_core_news_sm
```

Ejecutar las celdas de arriba hacia abajo. El modelo español verificado fue es_core_news_sm 3.8.0. `versiones_verificadas.txt` registra el entorno de referencia, incluida la compilación CPU de PyTorch; no debe usarse para reemplazar indiscriminadamente una instalación con CUDA.

Los tokenizadores BPE se entrenan localmente sobre tres oraciones incluidas en el notebook. No se descargan pesos de modelos de lenguaje. Las lematizaciones son estimaciones del modelo español, y los embeddings visualizados no han sido entrenados.

## Consultar la revisión

`Informe_Correcciones.md` explica los cambios y la evidencia. `verificacion.json` registra ejecución y versiones. `Inventario_Figuras.md` corresponde a las 25 leyendas; `Prompts_Figuras.md` contiene las especificaciones de regeneración. `laboratorio_clase_1.py` reúne el código del notebook en su orden de ejecución.

La edición está preparada para incorporar al repositorio. La publicación del sitio depende de su proceso de construcción; no se realizó un despliegue.
