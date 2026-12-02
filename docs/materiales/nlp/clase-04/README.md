# Clase 4: fastText

Abra `4_FastText_Para_GitHub.ipynb` en Jupyter o Colab y ejecute sus celdas en orden. Mantenga `clase-4` al mismo nivel que el notebook para que las imágenes relativas se conserven al integrarlo en el generador del sitio. El notebook principal `4_FastText_Corregido.ipynb`, entregado por separado, incorpora las imágenes.

En un entorno nuevo, instale `requirements.txt`. Las versiones efectivamente utilizadas están en `versiones_verificadas.txt`; en Colab puede conservar el PyTorch incluido. El laboratorio principal funciona en CPU, sin Drive ni descarga de corpus o modelos. El contraste nativo es opcional: necesita el módulo fasttext; `requirements_nativo_opcional.txt` identifica la distribución binaria utilizada. Si no está instalado, esa celda muestra que se omitió el contraste y permite continuar.

Los HTML `Curva_SGNS`, `PCA_Palabras`, `Cosenos_Originales` y `Normas_Fragmentos` contienen Plotly y se abren directamente en un navegador. Los nombres de PCA aparecen al pasar el cursor. Se incluyen PNG calculados de respaldo para visores estáticos.

`laboratorio_clase_4.py` reúne el código para un entorno IPython/Jupyter. `datos_laboratorio.npz` almacena resultados numéricos sin objetos pickle. `render_static_plots.py` reproduce los PNG desde esos datos con las dependencias de `requirements_graficos.txt`.

El informe detalla cambios, resultados y diferencias con la biblioteca nativa. `Inventario_Figuras.md` relaciona imágenes y figuras; `Prompts_Figuras.md` conserva las especificaciones visuales. Los CSV exponen conteos, hashing, entrenamiento, coberturas y contribuciones. `verificacion.json` conserva configuración, comprobaciones, versiones y hashes del código fuente consultado.
