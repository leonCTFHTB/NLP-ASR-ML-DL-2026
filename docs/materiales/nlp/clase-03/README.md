# Clase 3: GloVe

Abra `3_GloVe_Para_GitHub.ipynb` en Jupyter o Colab y ejecute las celdas en orden. Mantenga la carpeta `clase-3` al mismo nivel que el notebook para conservar las rutas al integrarlo en el generador de su sitio. La versión principal `3_GloVe_Corregido.ipynb`, entregada por separado, incorpora las ilustraciones.

Para un entorno nuevo puede instalar `requirements.txt`. Las versiones observadas están en `versiones_verificadas.txt`; en Colab puede conservar el PyTorch incluido. El laboratorio usa CPU y no requiere Drive, descargas de corpus ni modelos preentrenados.

Los archivos `Mapa_Coocurrencias.html`, `Funcion_Peso.html` y `Animacion_GloVe.html` contienen Plotly y se abren directamente en un navegador. Los controles pueden no funcionar en visores estáticos de notebooks; hay PNG de respaldo. En la animación, los nombres de palabras y las coordenadas se consultan mediante hover.

`laboratorio_clase_3.py` reúne el código en orden para un entorno IPython/Jupyter. `datos_laboratorio.npz` contiene resultados numéricos de la ejecución y no utiliza objetos pickle. `render_static_plots.py` reproduce las vistas estáticas desde esos datos con las dependencias opcionales de `requirements_graficos.txt`.

El informe explica cambios y límites. El inventario relaciona los nombres de imagen con las figuras, los prompts registran las especificaciones visuales y `verificacion.json` conserva configuración y resultados. Los CSV exponen los valores de las principales comprobaciones.
