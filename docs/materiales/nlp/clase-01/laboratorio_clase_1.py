# Código del notebook en orden de ejecución. Requiere las dependencias indicadas.

# --- SETUP ---
from collections import Counter
from pathlib import Path
import importlib.metadata as md
import unicodedata
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from IPython.display import display
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from nltk.stem import SnowballStemmer
import spacy
import plotly.graph_objects as go

PALETA = {
    "fondo": "#10131c", "panel": "#1c2233", "texto": "#e8e7ee",
    "titulo": "#A79Fe3", "azul": "#91b9e3", "dorado": "#d9c58f",
    "durazno": "#d6a487", "destacado": "#a091e3",
}
VERSIONES = {p: md.version(p) for p in
             ("torch", "tokenizers", "nltk", "spacy", "numpy", "pandas", "plotly")}
display(pd.Series(VERSIONES, name="Versión observada").to_frame())
print("Dispositivo de los ejemplos: CPU. No se necesita Google Drive ni GPU.")

# --- NORMALIZE ---
def normalize_text(text: str, *, lowercase: bool = False,
                   strip_marks: bool = False) -> str:
    """NFC por defecto; las transformaciones con pérdida son explícitas.

    strip_marks elimina todas las marcas Unicode Mn, incluida la de la ñ.
    No elimina puntuación ni une palabras separadas por signos.
    """
    if not isinstance(text, str):
        raise TypeError("text debe ser una cadena")
    result = unicodedata.normalize("NFC", text)
    if lowercase:
        result = result.lower()
    if strip_marks:
        result = "".join(ch for ch in unicodedata.normalize("NFD", result)
                         if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", result)

ejemplos = ["café", "cafe\u0301", "Él pagó el año pasado.", "sí / si", "año / ano"]
tabla_normalizacion = pd.DataFrame({
    "Entrada (repr)": [repr(s) for s in ejemplos],
    "NFC": [normalize_text(s) for s in ejemplos],
    "NFC + minúsculas": [normalize_text(s, lowercase=True) for s in ejemplos],
    "Minúsculas + quitar marcas": [normalize_text(s, lowercase=True, strip_marks=True)
                                  for s in ejemplos],
})
display(tabla_normalizacion)

assert normalize_text("café") == normalize_text("cafe\u0301")
assert normalize_text("año") != normalize_text("ano")
assert normalize_text("año", strip_marks=True) == "ano"
assert normalize_text("sí") != normalize_text("si")
assert normalize_text("gató", lowercase=True) != normalize_text("GATO", lowercase=True)

# --- BPE ---
def pair_counts(sequences):
    """Cuenta pares adyacentes; incluye apariciones solapadas."""
    return Counter(pair for seq in sequences for pair in zip(seq, seq[1:]))

def merge_pair(sequence, pair):
    """Reemplaza el par sin solapamiento, recorriendo de izquierda a derecha."""
    result, i = [], 0
    while i < len(sequence):
        if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == pair:
            result.append(sequence[i] + sequence[i + 1])
            i += 2
        else:
            result.append(sequence[i])
            i += 1
    return tuple(result)

def train_toy_bpe(corpus, max_merges=3, min_frequency=1):
    """BPE de caracteres sobre piezas ya separadas; desempate lexicográfico.

    corpus contiene cadenas no vacías; las repeticiones cuentan frecuencia.
    No añade símbolos de fin de palabra ni normaliza ni cruza entre piezas.
    """
    corpus = list(corpus)
    if not corpus or any(not isinstance(s, str) or not s for s in corpus):
        raise ValueError("Se necesita un corpus no vacío de cadenas no vacías")
    if max_merges < 0 or min_frequency < 1:
        raise ValueError("max_merges >= 0 y min_frequency >= 1")
    sequences = [tuple(s) for s in corpus]
    vocab = set(ch for seq in sequences for ch in seq)
    merges, history = [], []
    for step in range(1, max_merges + 1):
        counts = pair_counts(sequences)
        if not counts:
            break
        # Mayor frecuencia; en empate, menor par en orden lexicográfico.
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < min_frequency:
            break
        sequences = [merge_pair(seq, pair) for seq in sequences]
        merges.append(pair)
        vocab.add("".join(pair))
        history.append({"Paso": step, "Par": pair, "Frecuencia": counts[pair],
                        "Primera pieza": " · ".join(sequences[0])})
    return vocab, merges, history

def encode_toy_bpe(text, merges, alphabet):
    """Aplica las reglas aprendidas en su orden, sin recalcular frecuencias."""
    if not isinstance(text, str):
        raise TypeError("text debe ser una cadena")
    uncovered = set(text) - set(alphabet)
    if uncovered:
        raise ValueError(f"Caracteres fuera del alfabeto didáctico: {sorted(uncovered)}")
    sequence = tuple(text)
    for pair in merges:
        sequence = merge_pair(sequence, pair)
    return sequence

toy_corpus = ["aaab", "aaab"]
toy_vocab, toy_merges, toy_history = train_toy_bpe(toy_corpus)
display(pd.DataFrame(toy_history))
print("Vocabulario:", sorted(toy_vocab))
print("Entrada nueva aab:", encode_toy_bpe("aab", toy_merges, {"a", "b"}))

assert pair_counts([tuple("aaab")] * 2) == {("a", "a"): 4, ("a", "b"): 2}
assert toy_merges == [("a", "a"), ("a", "b"), ("aa", "ab")]
assert toy_history[0]["Primera pieza"] == "aa · a · b"
assert encode_toy_bpe("aab", toy_merges, {"a", "b"}) == ("aa", "b")
assert len(train_toy_bpe(["a"], max_merges=99)[1]) == 0

# --- LINGUISTIC ---
# El modelo se instala una sola vez con: python -m spacy download es_core_news_sm
# Sin el modelo, la celda se detiene con una instrucción concreta; no inventa lemas.
try:
    nlp_es = spacy.load("es_core_news_sm")
except OSError as exc:
    raise RuntimeError(
        "Falta es_core_news_sm. Ejecutá en otra celda:\n"
        "import sys, subprocess\n"
        "subprocess.run([sys.executable, '-m', 'spacy', 'download', "
        "'es_core_news_sm'], check=True)"
    ) from exc
stemmer = SnowballStemmer("spanish")

def process_linguistic_pipeline(text: str) -> pd.DataFrame:
    """Compara formas, stems, lemas y POS sobre LOS MISMOS tokens de spaCy."""
    doc = nlp_es(normalize_text(text))  # Conserva tildes, ñ, puntuación y caja.
    rows = []
    for token in doc:
        if token.is_space:
            continue
        rows.append({
            "Texto": token.text, "Inicio": token.idx,
            "Fin": token.idx + len(token.text),
            "Stem": stemmer.stem(token.text.lower()) if token.is_alpha else None,
            "Lema estimado": token.lemma_, "POS estimado": token.pos_,
        })
    return pd.DataFrame(rows, columns=["Texto", "Inicio", "Fin", "Stem",
                                       "Lema estimado", "POS estimado"])

sample_text = "¡Los estudiantes ESTUDIABAN y comieron manzanas en la universidad!"
tabla_linguistica = process_linguistic_pipeline(sample_text)
display(tabla_linguistica)
print("Modelo spaCy:", nlp_es.meta["name"], nlp_es.meta["version"])
print("Snowball real:", {w: stemmer.stem(w) for w in ("universo", "universidad", "comiendo")})
assert all(sample_text[int(row.Inicio):int(row.Fin)] == row.Texto
           for row in tabla_linguistica.itertuples())

# --- HF ---
train_texts = [
    "El gato juega en el jardín con el perro.",
    "Los gatos y los perros son animales domésticos.",
    "El perro corre felizmente en el jardín.",
]
input_text = "El gato corre en el jardín"

# Dos BPE ajustados sobre train. No se necesita descargar un modelo de lenguaje.
char_tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", dropout=None))
char_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
char_tokenizer.train_from_iterator(
    train_texts,
    trainer=trainers.BpeTrainer(vocab_size=100, min_frequency=2,
                               special_tokens=["[PAD]", "[UNK]"], show_progress=False),
)

byte_tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", dropout=None))
byte_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
byte_tokenizer.decoder = decoders.ByteLevel()
byte_tokenizer.train_from_iterator(
    train_texts,
    trainer=trainers.BpeTrainer(
        vocab_size=320, min_frequency=2, special_tokens=["[PAD]", "[UNK]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    ),
)
encoding = char_tokenizer.encode(input_text, add_special_tokens=False)
tabla_tokens = pd.DataFrame({"Posición": range(len(encoding.ids)),
                             "Token": encoding.tokens, "ID": encoding.ids,
                             "Span (inicio, fin)": encoding.offsets})
display(tabla_tokens)
print("Vocabulario real / objetivo:", char_tokenizer.get_vocab_size(), "/", 100)
print("Cantidad de tokens M:", len(encoding.ids))

rare_text = "pingüino 🦜"
char_rare = char_tokenizer.encode(rare_text, add_special_tokens=False)
byte_rare = byte_tokenizer.encode(rare_text, add_special_tokens=False)
print("Texto no visto:", rare_text)
print("BPE de caracteres:", char_rare.tokens)
print("BPE de bytes, piezas visibles:", byte_rare.tokens)
print("BPE de bytes, reconstrucción:", byte_tokenizer.decode(byte_rare.ids))
assert char_tokenizer.token_to_id("[UNK]") in char_rare.ids
assert byte_tokenizer.token_to_id("[UNK]") not in byte_rare.ids
assert byte_tokenizer.decode(byte_rare.ids) == rare_text

# --- EMBED ---
torch.manual_seed(42)
vocab_size = char_tokenizer.get_vocab_size()
embedding_dim = 16
pad_id = char_tokenizer.token_to_id("[PAD]")
token_ids = torch.tensor(encoding.ids, dtype=torch.long)
embedding_layer = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
embedded = embedding_layer(token_ids)

print("IDs observados:", token_ids.tolist())
print("Pesos E:", tuple(embedding_layer.weight.shape))
print("Entrada:", tuple(token_ids.shape), "Salida H:", tuple(embedded.shape))
print("Primer vector, redondeado:", embedded[0].detach().numpy().round(3))
assert embedded.shape == (len(encoding.ids), embedding_dim)
assert token_ids.numel() > 0 and token_ids.min() >= 0 and token_ids.max() < vocab_size
assert torch.equal(embedded, embedding_layer.weight[token_ids])

# Repetir un ID consulta la misma fila de esta tabla estática.
repeated = torch.tensor([encoding.ids[0], encoding.ids[0]])
assert torch.equal(embedding_layer(repeated)[0], embedding_layer(repeated)[1])

# --- NUMERIC ---
# Ejemplo fijo de lookup: los números se eligen para poder comprobarlos a mano.
fixed_weights = torch.zeros((10, 3), dtype=torch.float32)
fixed_weights[2] = torch.tensor([0.2, -0.1, 0.4])  # El
fixed_weights[5] = torch.tensor([0.5, 0.3, -0.2])  # gato
fixed_weights[8] = torch.tensor([-0.4, 0.8, 0.1])  # duerme
fixed_layer = nn.Embedding.from_pretrained(fixed_weights.clone(), freeze=False, padding_idx=0)
fixed_ids = torch.tensor([2, 5, 8, 5], dtype=torch.long)
fixed_output = fixed_layer(fixed_ids)
display(pd.DataFrame(fixed_output.detach().numpy(),
                     index=["El (2)", "gato (5)", "duerme (8)", "gato (5)"],
                     columns=["Componente 0", "Componente 1", "Componente 2"]))
assert fixed_output.shape == (4, 3)
assert torch.equal(fixed_output[1], fixed_output[3])

# Ahora comprobar qué actualiza el backward: solo filas consultadas, excepto PAD.
fixed_layer.zero_grad(set_to_none=True)
fixed_output.sum().backward()
expected_grad = torch.zeros_like(fixed_weights)
expected_grad[2] = 1
expected_grad[5] = 2
expected_grad[8] = 1
assert torch.equal(fixed_layer.weight.grad, expected_grad)
print("Gradiente comprobado: la fila gato se acumuló dos veces.")

# --- MEMORY ---
def embedding_memory(vocab_size: int, dim: int, dtype=torch.float32) -> dict:
    """Cuenta solo los datos de pesos; no reserva la matriz completa."""
    if not isinstance(vocab_size, int) or not isinstance(dim, int):
        raise TypeError("vocab_size y dim deben ser enteros")
    if vocab_size <= 0 or dim <= 0:
        raise ValueError("vocab_size y dim deben ser positivos")
    item_bytes = torch.empty((), dtype=dtype).element_size()
    nbytes = vocab_size * dim * item_bytes
    return {"|V|": vocab_size, "d": dim, "bytes/elemento": item_bytes,
            "Parámetros": vocab_size * dim, "Bytes de pesos": nbytes,
            "MB": nbytes / 10**6, "MiB": nbytes / 2**20}

memoria = pd.DataFrame([embedding_memory(50_000, d) for d in (300, 4096)])
display(memoria)
assert memoria["Bytes de pesos"].tolist() == [60_000_000, 819_200_000]
assert embedding_memory(50_000, 4096)["MiB"] == 781.25
actual_bytes = embedding_layer.weight.numel() * embedding_layer.weight.element_size()
assert actual_bytes == embedding_memory(vocab_size, embedding_dim)["Bytes de pesos"]
print("Tabla pequeña observada:", actual_bytes, "bytes de datos FP32.")

# --- PLOT ---
def validate_plot_inputs(matrix, x_labels, y_labels):
    """Valida una matriz 2D finita y la cantidad de etiquetas de cada eje."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("Se necesita una matriz 2D no vacía")
    if not np.isfinite(matrix).all():
        raise ValueError("La matriz debe contener valores finitos")
    if matrix.shape != (len(y_labels), len(x_labels)):
        raise ValueError("Las etiquetas no coinciden con la forma de la matriz")
    return matrix

def plot_embedding_heatmap(matrix, x_labels, y_labels) -> go.Figure:
    """Color = valor; X = componente; Y = posición del token."""
    matrix = validate_plot_inputs(matrix, x_labels, y_labels)
    bound = max(float(np.abs(matrix).max()), np.finfo(float).eps)
    fig = go.Figure(go.Heatmap(
        z=matrix, x=list(x_labels), y=list(y_labels), zmin=-bound, zmax=bound,
        colorscale=[[0, PALETA["azul"]], [0.5, PALETA["fondo"]], [1, PALETA["durazno"]]],
        colorbar={"title": {"text": "Valor de la<br>componente"}},
        hovertemplate="Componente: %{x}<br>Posición/token: %{y}<br>Valor: %{z:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title="Tabla de valores de embeddings iniciales (sin entrenamiento)",
        xaxis_title="Índice de componente: no una característica lingüística nombrada",
        yaxis_title="Posición y token en la secuencia", height=520,
        paper_bgcolor=PALETA["fondo"], plot_bgcolor=PALETA["panel"],
        font={"color": PALETA["texto"]}, margin={"l": 180, "r": 60, "t": 90, "b": 100},
    )
    fig.update_yaxes(autorange="reversed")
    return fig

def plot_embedding_surface(matrix, x_labels, y_labels) -> go.Figure:
    """Superficie ilustrativa de valores; usa exclusivamente sus argumentos."""
    matrix = validate_plot_inputs(matrix, x_labels, y_labels)
    bound = max(float(np.abs(matrix).max()), np.finfo(float).eps)
    fig = go.Figure(go.Surface(
        z=matrix, x=np.arange(matrix.shape[1]), y=np.arange(matrix.shape[0]),
        cmin=-bound, cmax=bound,
        colorscale=[[0, PALETA["azul"]], [0.5, PALETA["panel"]], [1, PALETA["durazno"]]],
        colorbar={"title": {"text": "Valor"}},
        hovertemplate="Índice de componente: %{x}<br>Posición: %{y}<br>Valor: %{z:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title="Superficie de una tabla: la altura representa un valor, no una distancia semántica",
        scene={"xaxis": {"title": "Componente", "tickvals": list(range(len(x_labels))),
                          "ticktext": list(x_labels)},
               "yaxis": {"title": "Posición/token", "tickvals": list(range(len(y_labels))),
                          "ticktext": list(y_labels)},
               "zaxis": {"title": "Valor numérico"},
               "camera": {"eye": {"x": 1.6, "y": -1.7, "z": 1.2}},
               "bgcolor": PALETA["fondo"]},
        paper_bgcolor=PALETA["fondo"], font={"color": PALETA["texto"]}, height=620,
        margin={"l": 30, "r": 30, "t": 100, "b": 30},
    )
    return fig

embedding_matrix = embedded.detach().cpu().numpy()
x_labels = [f"Dim {j}" for j in range(embedding_dim)]
y_labels = [f"{i}: {tok} (ID {idx})"
            for i, (tok, idx) in enumerate(zip(encoding.tokens, encoding.ids))]
fig_heatmap = plot_embedding_heatmap(embedding_matrix, x_labels, y_labels)
fig_surface = plot_embedding_surface(embedding_matrix, x_labels, y_labels)
fig_heatmap.show()
fig_surface.show()

# --- CHECKS ---
# Contraejemplo verificable: la inferencia BPE no equivale a longest-prefix.
def longest_prefix_demo(text, vocabulary):
    pieces = []
    while text:
        matches = [p for p in vocabulary if text.startswith(p)]
        if not matches:
            raise ValueError("Prefijo no cubierto")
        best = max(matches, key=lambda s: (len(s), s))
        pieces.append(best)
        text = text[len(best):]
    return tuple(pieces)

counter_merges = [("b", "c"), ("a", "b")]
counter_vocab = {"a", "b", "c", "bc", "ab"}
assert encode_toy_bpe("abc", counter_merges, {"a", "b", "c"}) == ("a", "bc")
assert longest_prefix_demo("abc", counter_vocab) == ("ab", "c")

# Cobertura: cada cadena de {a,b} de largo 0..5 se reconstruye sin pérdidas.
from itertools import product
for size in range(6):
    for letters in product("ab", repeat=size):
        text = "".join(letters)
        assert "".join(encode_toy_bpe(text, toy_merges, {"a", "b"})) == text
try:
    encode_toy_bpe("á", toy_merges, {"a", "b"})
except ValueError:
    pass
else:
    raise AssertionError("El BPE didáctico debe rechazar un carácter no cubierto")

# Prueba del gráfico con OTRAS etiquetas y otra matriz: detecta dependencias globales.
probe = np.array([[-7., 1., 0.], [2., 3., 4.]])
probe_fig = plot_embedding_surface(probe, ["x", "y", "z"], ["fila A", "fila B"])
assert list(probe_fig.layout.scene.yaxis.ticktext) == ["fila A", "fila B"]
assert np.array_equal(np.asarray(probe_fig.data[0].z), probe)
probe_heat = plot_embedding_heatmap(probe, ["x", "y", "z"], ["fila A", "fila B"])
assert probe_heat.data[0].zmin == -7.0 and probe_heat.data[0].zmax == 7.0
print("Comprobaciones aprobadas: normalización, BPE, cobertura, lookup, gradientes, memoria y gráficos.")