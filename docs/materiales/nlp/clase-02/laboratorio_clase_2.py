# Código del notebook en orden de ejecución. Entorno IPython/Jupyter.

# --- SETUP ---
from pathlib import Path
from collections import Counter
from itertools import islice
import importlib.metadata as metadata
import hashlib
import json
import time
import unicodedata
import urllib.request
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import nltk
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import display

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(2)  # Evita sobrecarga en estas matrices pequeñas de CPU.
PALETA = {"fondo": "#10131c", "panel": "#1c2233", "texto": "#e8e7ee",
          "titulo": "#A79Fe3", "azul": "#91b9e3", "dorado": "#d9c58f",
          "durazno": "#d6a487", "violeta": "#a091e3"}
VERSIONES = {p: metadata.version(p) for p in ("torch", "numpy", "pandas", "plotly", "nltk")}
display(pd.Series(VERSIONES, name="Versión observada").to_frame())
print("Ejemplos pequeños: CPU. SGNS real: CUDA si está disponible; CPU en otro caso.")

# --- GEOMETRY ---
def cosine_matrix(matrix):
    """Coseno por pares; devuelve NaN si una fila tiene norma cero."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Se necesita una matriz 2D de valores finitos")
    norms = np.linalg.norm(matrix, axis=1)
    denominators = norms[:, None] * norms[None, :]
    result = np.full(denominators.shape, np.nan)
    np.divide(matrix @ matrix.T, denominators, out=result, where=denominators > 0)
    return np.clip(result, -1., 1.)

one_hot = np.eye(3)
display(pd.DataFrame(cosine_matrix(one_hot),
                     index=["perro", "gato", "coche"], columns=["perro", "gato", "coche"]))
example_vectors = np.array([[1., 0.], [2., 0.], [0., 1.], [-1., 0.], [0., 0.]])
display(pd.DataFrame(cosine_matrix(example_vectors),
                     index=["x", "2x", "ortogonal", "opuesto", "cero"],
                     columns=["x", "2x", "ortogonal", "opuesto", "cero"]))
assert np.array_equal(cosine_matrix(one_hot), np.eye(3))
assert np.isnan(cosine_matrix(example_vectors)[0, -1])
assert example_vectors[0] @ example_vectors[1] == 2.

# --- WINDOWS ---
def context_windows(sentences, radius=1, *, dynamic=False, seed=42, skip_ids=()):
    """Ventanas por oración. Excluye la posición central, no el ID de la palabra.

    skip_ids omite IDs en centro/contexto sin cerrar los huecos de sus posiciones.
    dynamic toma un radio uniforme en 1..radius para cada centro válido.
    """
    if not isinstance(radius, int) or radius < 1:
        raise ValueError("radius debe ser un entero >= 1")
    rng = np.random.default_rng(seed)
    skipped = set(skip_ids)
    for sentence_id, sentence in enumerate(sentences):
        for position, center in enumerate(sentence):
            if center in skipped:
                continue
            actual_radius = int(rng.integers(1, radius + 1)) if dynamic else radius
            context = [sentence[j] for j in range(max(0, position - actual_radius),
                                                 min(len(sentence), position + actual_radius + 1))
                       if j != position and sentence[j] not in skipped]
            if context:
                yield sentence_id, position, int(center), context

def skipgram_pairs(sentences, radius=1, **kwargs):
    for _, _, center, context in context_windows(sentences, radius, **kwargs):
        for neighbor in context:
            yield center, int(neighbor)

raw_text = "el gato come pescado y el perro bebe agua"
words = raw_text.split()
vocabulary = sorted(set(words))  # Orden estable: no depender de list(set(...)).
word_to_id = {word: i for i, word in enumerate(vocabulary)}
encoded_toy = [[word_to_id[word] for word in words]]
toy_pairs = torch.tensor(list(skipgram_pairs(encoded_toy, radius=1)), dtype=torch.long)
display(pd.DataFrame([(vocabulary[c], vocabulary[o]) for c, o in toy_pairs.tolist()],
                     columns=["Centro", "Contexto"]))
print("Vocabulario:", vocabulary, "Pares:", len(toy_pairs))
assert len(toy_pairs) == 16  # 2*(9-1), respetando bordes.
assert list(skipgram_pairs([[0, 0]], 1)) == [(0, 0), (0, 0)]
assert list(skipgram_pairs([[0], [1]], 1)) == []  # Sin cruces de oración.
assert len(list(skipgram_pairs([[0,1,2,3,4]], 2))) == 14

# --- NUMERIC_SG ---
# Tabla de salida con tres candidatos genéricos, todos en float64 para verificar.
numeric_v = torch.tensor([1., 0.], dtype=torch.float64, requires_grad=True)
numeric_U = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]],
                         dtype=torch.float64, requires_grad=True)
numeric_target = 1
numeric_logits = numeric_U @ numeric_v
numeric_probs = numeric_logits.softmax(0)
numeric_loss = F.cross_entropy(numeric_logits[None, :], torch.tensor([numeric_target]))
numeric_loss.backward()

with torch.no_grad():
    expected_grad_v = numeric_probs @ numeric_U - numeric_U[numeric_target]
    target_one_hot = F.one_hot(torch.tensor(numeric_target), 3).to(torch.float64)
    expected_grad_U = (numeric_probs - target_one_hot)[:, None] * numeric_v[None, :]
    updated_v = numeric_v - 0.1 * numeric_v.grad
display(pd.DataFrame({"Logit": numeric_logits.detach().numpy(),
                      "Probabilidad": numeric_probs.detach().numpy()}))
print("Pérdida =", float(numeric_loss.detach()))
print("Gradiente de pérdida en v =", numeric_v.grad.numpy())
print("Un descenso de tamaño 0.1 deja v =", updated_v.numpy())
assert torch.allclose(numeric_v.grad, expected_grad_v, atol=1e-12)
assert torch.allclose(numeric_U.grad, expected_grad_U, atol=1e-12)
assert torch.allclose(numeric_probs.sum(), torch.tensor(1., dtype=torch.float64))
assert abs(float(numeric_loss.detach()) - 1.4076059644443804) < 1e-12
# Una diferencia finita independiente comprueba el signo y la coordenada 0.
delta = torch.tensor([1e-6, 0.], dtype=torch.float64)
def nll_at(v):
    z = numeric_U.detach() @ v
    return torch.logsumexp(z, 0) - z[numeric_target]
finite_difference = (nll_at(numeric_v.detach() + delta) - nll_at(numeric_v.detach() - delta)) / 2e-6
assert torch.allclose(finite_difference, numeric_v.grad[0], atol=1e-8)

# --- SKIPGRAM_MODEL ---
class SkipGramSoftmax(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.E_in = nn.Embedding(vocab_size, dim)
        self.E_out = nn.Embedding(vocab_size, dim)
        with torch.no_grad():
            self.E_in.weight.normal_(0., 0.3)
            self.E_out.weight.normal_(0., 0.3)

    def forward(self, centers):
        # centers (B,) -> v (B,d) -> logits (B,|V|)
        return self.E_in(centers) @ self.E_out.weight.T

def train_toy_skipgram(pairs, vocab_size, *, dim=2, epochs=180, lr=0.05, seed=42):
    torch.manual_seed(seed)
    model = SkipGramSoftmax(vocab_size, dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    centers, targets = pairs[:, 0], pairs[:, 1]
    snapshots, losses = [], []

    def record():
        with torch.no_grad():
            snapshots.append(model.E_in.weight.detach().cpu().numpy().copy())
            losses.append(float(F.cross_entropy(model(centers), targets)))
    record()  # Estado verdadero de época 0: antes de cualquier actualización.
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(centers), targets)
        loss.backward()
        optimizer.step()
        record()  # Pesos y pérdida se observan después del mismo paso.
    return model, np.asarray(snapshots), np.asarray(losses)

sg_model, sg_history, sg_losses = train_toy_skipgram(toy_pairs, len(vocabulary))
print("Skip-gram: pérdida inicial/final", sg_losses[0], sg_losses[-1])
print("Snapshots:", sg_history.shape, "(épocas incluida 0, vocabulario, dimensión)")
assert sg_history.shape == (181, len(vocabulary), 2)
assert np.isfinite(sg_losses).all() and sg_losses[-1] < sg_losses[0]

# --- ANIMATION ---
def animate_embeddings(history, losses, labels, anchor, *, title, stride=5):
    """Animación de vectores 2D reales, cosenos y pérdida del MISMO estado."""
    history, losses = np.asarray(history), np.asarray(losses)
    if history.ndim != 3 or history.shape[2] != 2:
        raise ValueError("Esta vista requiere embeddings entrenados con d=2")
    if history.shape[0] != len(losses) or history.shape[1] != len(labels):
        raise ValueError("No coinciden historial, pérdidas y etiquetas")
    if not np.isfinite(history).all() or not np.isfinite(losses).all():
        raise ValueError("Los datos deben ser finitos")
    if anchor not in labels or stride < 1:
        raise ValueError("Ancla no encontrada o stride inválido")
    anchor_id = list(labels).index(anchor)
    steps = sorted(set(range(0, len(losses), stride)) | {len(losses)-1})
    fig = make_subplots(rows=1, cols=2, column_widths=[0.65, 0.35],
                        subplot_titles=["E_in: coordenadas y coseno al ancla", "Pérdida media de entrenamiento"])
    def traces_at(epoch):
        points = history[epoch]
        cosines = cosine_matrix(points)[anchor_id]
        line_x, line_y = [], []
        for x, y in points:
            line_x += [0., float(x), None]
            line_y += [0., float(y), None]
        return [
            go.Scatter(x=line_x, y=line_y, mode="lines", line={"color": PALETA["azul"], "width": 1},
                       hoverinfo="skip", showlegend=False),
            go.Scatter(x=points[:,0].tolist(), y=points[:,1].tolist(), mode="markers+text", text=list(labels),
                       textposition="top center", customdata=cosines.tolist(),
                       marker={"size": 13, "color": cosines.tolist(), "cmin": -1, "cmax": 1,
                               "colorscale": [[0, PALETA["azul"]],[0.5, PALETA["panel"]],[1, PALETA["durazno"]]],
                               "colorbar": {"title": {"text": "Coseno"}, "x": 0.57, "len": 0.75}},
                       hovertemplate="%{text}<br>x=%{x:.3f}, y=%{y:.3f}<br>Coseno=%{customdata:.3f}<extra></extra>",
                       showlegend=False),
            go.Scatter(x=list(range(epoch+1)), y=losses[:epoch+1].tolist(), mode="lines",
                       line={"color": PALETA["dorado"], "width": 3}, showlegend=False),
        ]
    initial = traces_at(0)
    fig.add_trace(initial[0], row=1, col=1)
    fig.add_trace(initial[1], row=1, col=1)
    fig.add_trace(initial[2], row=1, col=2)
    fig.frames = [go.Frame(name=str(e), data=traces_at(e), traces=[0,1,2],
                           layout={"title": {"text": f"{title} · época {e}"}}) for e in steps]
    frame_options = {"mode":"immediate", "frame":{"duration":80,"redraw":True},
                     "transition":{"duration":0}}
    fig.update_layout(title=f"{title} · época 0", height=620,
                      paper_bgcolor=PALETA["fondo"], plot_bgcolor=PALETA["panel"],
                      font={"color":PALETA["texto"]}, margin={"l":55,"r":35,"t":85,"b":110},
                      updatemenus=[{"type":"buttons","x":0,"y":-0.13,"showactive":False,
                                    "buttons":[{"label":"Reproducir","method":"animate",
                                                "args":[None,{**frame_options,"fromcurrent":True}]},
                                               {"label":"Pausar","method":"animate",
                                                "args":[[None],{"mode":"immediate","frame":{"duration":0,"redraw":False}}]}]}],
                      sliders=[{"x":0.20,"len":0.78,"y":-0.13,"active":0,
                                "currentvalue":{"prefix":"Época: "},
                                "steps":[{"label":str(e),"method":"animate","args":[[str(e)],frame_options]}
                                         for e in steps]}])
    bound = float(np.abs(history).max()) + 0.5
    fig.update_xaxes(title_text="Componente 0", range=[-bound,bound], row=1,col=1)
    fig.update_yaxes(title_text="Componente 1", range=[-bound,bound], scaleanchor="x", scaleratio=1, row=1,col=1)
    fig.update_xaxes(title_text="Época (0 = inicial)", range=[0,len(losses)-1], row=1,col=2)
    fig.update_yaxes(title_text="NLL media por ejemplo", range=[0,float(losses.max())*1.08], row=1,col=2)
    return fig

sg_animation = animate_embeddings(sg_history, sg_losses, vocabulary, "gato", title="Skip-gram con softmax: corpus de juguete")
sg_animation.show()
assert sg_animation.frames[0].name == "0" and sg_animation.frames[-1].name == "180"

# --- NEIGHBORS ---
def nearest_neighbors(weights, labels, query, *, top_k=5, exclude_ids=()):
    weights = np.asarray(weights)
    if weights.ndim != 2 or weights.shape[0] != len(labels) or not np.isfinite(weights).all():
        raise ValueError("Matriz de vectores y etiquetas incompatibles")
    if top_k < 1:
        raise ValueError("top_k debe ser >= 1")
    if query not in labels:
        raise KeyError(f"Palabra fuera del vocabulario: {query}")
    query_id = list(labels).index(query)
    if np.linalg.norm(weights[query_id]) == 0:
        raise ValueError("El vector de la consulta tiene norma cero")
    norms = np.linalg.norm(weights, axis=1)
    denominator = norms * norms[query_id]
    sims = np.divide(weights @ weights[query_id], denominator,
                     out=np.full(len(labels), np.nan), where=denominator>0)
    excluded = set(exclude_ids) | {query_id}
    candidates = [i for i in range(len(labels)) if i not in excluded and np.isfinite(sims[i])]
    candidates.sort(key=lambda i:(-sims[i], labels[i]))
    return pd.DataFrame([(labels[i], float(np.clip(sims[i],-1,1))) for i in candidates[:top_k]],
                        columns=["Vecino", "Coseno en E_in"])

display(nearest_neighbors(sg_history[-1], vocabulary, "gato"))
sg_cosine_table = pd.DataFrame(cosine_matrix(sg_history[-1]), index=vocabulary, columns=vocabulary)
display(sg_cosine_table.round(3))

# La misma matriz de logits puede mantenerse con cosenos de E_in diferentes.
ein_demo = np.array([[1.,1.],[1.,-1.],[0.,1.]])
eout_demo = np.array([[1.,0.],[0.,1.],[1.,1.]])
A = np.diag([2.,0.5])
ein_transformed, eout_transformed = ein_demo @ A, eout_demo @ np.linalg.inv(A).T
assert np.allclose(ein_demo @ eout_demo.T, ein_transformed @ eout_transformed.T)
assert not np.allclose(cosine_matrix(ein_demo), cosine_matrix(ein_transformed))
print("Comprobado: mismos logits no fijan todos los cosenos entre filas de E_in.")

# --- SGNS_MODEL ---
class SkipGramNegativeSampling(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.E_in = nn.Embedding(vocab_size, dim)
        self.E_out = nn.Embedding(vocab_size, dim)
        with torch.no_grad():
            self.E_in.weight.uniform_(-0.5/dim, 0.5/dim)
            self.E_out.weight.zero_()

    def scores(self, centers, positives, negatives):
        if centers.ndim != 1 or positives.shape != centers.shape:
            raise ValueError("centers y positives deben tener forma (B,)")
        if negatives.ndim != 2 or negatives.shape[0] != len(centers) or negatives.shape[1] < 1:
            raise ValueError("negatives debe tener forma (B,K), con K>=1")
        v = self.E_in(centers)                    # (B,d)
        positive_scores = (v*self.E_out(positives)).sum(-1)  # (B,)
        negative_scores = (v[:,None,:]*self.E_out(negatives)).sum(-1)  # (B,K)
        return positive_scores, negative_scores

    def forward(self, centers, positives, negatives):
        pos, neg = self.scores(centers, positives, negatives)
        return (-F.logsigmoid(pos) - F.logsigmoid(-neg).sum(1)).mean()

def noise_distribution(counts, exponent=0.75, exclude_ids=()):
    counts = torch.as_tensor(counts, dtype=torch.float64).clone()
    if counts.ndim!=1 or not torch.isfinite(counts).all() or (counts<0).any():
        raise ValueError("counts debe ser un vector finito no negativo")
    if not np.isfinite(exponent) or exponent <= 0:
        raise ValueError("El exponente debe ser positivo")
    weights = counts.pow(exponent)
    for index in exclude_ids:
        weights[index] = 0
    if weights.sum() <= 0:
        raise ValueError("La distribución de ruido necesita masa positiva")
    return weights / weights.sum()

def sample_noise(q, batch_size, k, *, generator):
    if batch_size < 1 or k < 1:
        raise ValueError("batch_size y k deben ser positivos")
    # Muestreo con reemplazo. No se rechazan colisiones con el positivo.
    return torch.multinomial(q, batch_size*k, replacement=True,
                             generator=generator).reshape(batch_size,k)

torch.manual_seed(7)
probe_sgns = SkipGramNegativeSampling(4,2)
probe_centers, probe_pos, probe_neg = torch.tensor([0]),torch.tensor([1]),torch.tensor([[2]])
assert probe_sgns.scores(probe_centers,probe_pos,probe_neg)[1].shape == (1,1)
assert abs(float(probe_sgns(probe_centers,probe_pos,probe_neg).detach()) - 2*np.log(2)) < 1e-6
with torch.no_grad():
    probe_sgns.E_out.weight.fill_(0.2)
probe_sgns(probe_centers,probe_pos,probe_neg).backward()
assert torch.equal(probe_sgns.E_in.weight.grad[1:], torch.zeros(3,2))
assert probe_sgns.E_out.weight.grad[2].abs().sum()>0
assert probe_sgns.E_in.weight.grad[2].abs().sum()==0
q_probe = noise_distribution([16,1])
assert torch.allclose(q_probe, torch.tensor([8/9,1/9],dtype=torch.float64))
print("SGNS: formas B=1,K=1 y actualización de la tabla correcta comprobadas.")

# --- REAL_DATA ---
CESS_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/cess_esp.zip"
CESS_SHA256 = "ae5b12898039e51911ae16d25c4822cb92adcfc034a2e12b57676d21d3c94884"

def load_cess(cache_root=Path("datos_word2vec")):
    """Descarga una URL pública fija, valida SHA-256 y usa el lector de NLTK."""
    cache_root = Path(cache_root).resolve()
    archive = cache_root / "corpora" / "cess_esp.zip"
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        with urllib.request.urlopen(CESS_URL, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != CESS_SHA256:
            raise ValueError("CESS-ESP cambió: revisar la fuente antes de aceptar la descarga")
        archive.write_bytes(payload)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != CESS_SHA256:
        raise ValueError("El archivo CESS-ESP local no coincide con el checksum documentado")
    if str(cache_root) not in nltk.data.path:
        nltk.data.path.insert(0,str(cache_root))
    from nltk.corpus import cess_esp
    return cess_esp

def normalize_corpus_sentence(sentence):
    # Decisión didáctica: conservar solo tokens alfabéticos, NFC y minúsculas.
    # El radio se medirá sobre esta secuencia filtrada; se conservan tildes y ñ.
    normalized = (unicodedata.normalize("NFC",w).lower() for w in sentence)
    return [w for w in normalized if w.isalpha()]

assert normalize_corpus_sentence(["cafe\u0301","NIÑO",",","Nueva_York"]) == ["café","niño"]

cess = load_cess()
selected_file_ids = sorted(cess.fileids())[:30]
train_file_ids, heldout_file_ids = selected_file_ids[:25], selected_file_ids[25:]
assert set(train_file_ids).isdisjoint(heldout_file_ids)
train_sentences = [normalize_corpus_sentence(s) for s in islice(cess.sents(train_file_ids),250)]
heldout_sentences = [normalize_corpus_sentence(s) for s in islice(cess.sents(heldout_file_ids),50)]
train_counts = Counter(w for sentence in train_sentences for w in sentence)
eligible = sorted((w for w,c in train_counts.items() if c>=2), key=lambda w:(-train_counts[w],w))[:3999]
real_vocabulary = ["[UNK]"] + eligible
real_word_to_id = {w:i for i,w in enumerate(real_vocabulary)}
real_encoded = [[real_word_to_id.get(w,0) for w in sentence] for sentence in train_sentences]
real_counts = torch.tensor([0]+[train_counts[w] for w in eligible],dtype=torch.float64)
q_real = noise_distribution(real_counts,exclude_ids=(0,))
MAX_PAIRS = 50_000
real_pairs = torch.tensor(list(islice(skipgram_pairs(real_encoded,radius=2,dynamic=True,
                                                   seed=SEED,skip_ids=(0,)),MAX_PAIRS)),dtype=torch.long)
heldout_tokens = [w for sentence in heldout_sentences for w in sentence]
heldout_oov_rate = sum(w not in real_word_to_id for w in heldout_tokens)/max(1,len(heldout_tokens))
assert len(real_pairs)>0 and real_pairs.shape[1]==2
assert (real_pairs>0).all() and real_pairs.max()<len(real_vocabulary)
assert torch.isclose(q_real.sum(),torch.tensor(1.,dtype=torch.float64)) and q_real[0]==0
real_data_report = {"archivos_train_seleccionados":len(train_file_ids),
                    "archivos_reserva_seleccionados":len(heldout_file_ids),
                    "oraciones_train":len(train_sentences), "oraciones_reserva":len(heldout_sentences),
                    "tokens_train_filtrados":sum(map(len,train_sentences)),
                    "entradas_vocabulario_con_UNK":len(real_vocabulary),
                    "pares_observados_utilizados":len(real_pairs), "radio_maximo":2,
                    "ventana_dinamica":True,"tasa_OOV_reserva":heldout_oov_rate,
                    "sha256_corpus":CESS_SHA256}
display(pd.Series(real_data_report,name="Datos observados").to_frame())
display(pd.DataFrame([(real_vocabulary[c],real_vocabulary[o]) for c,o in real_pairs[:12].tolist()],
                     columns=["Centro real","Vecino real"]))

# --- REAL_TRAIN ---
def train_sgns(pairs, q, vocab_size, *, dim=32, k=5, epochs=3, batch_size=256,
               lr=0.01, seed=42, device=torch.device("cpu")):
    """Entrena pares observados. Evalúa un subconjunto y negativos FIJOS por época."""
    torch.manual_seed(seed)
    model = SkipGramNegativeSampling(vocab_size,dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    order_rng = torch.Generator().manual_seed(seed+1)
    noise_rng = torch.Generator().manual_seed(seed+2)
    evaluation_rng = torch.Generator().manual_seed(seed+3)
    evaluation_pairs = pairs[:min(512,len(pairs))]
    evaluation_negatives = sample_noise(q,len(evaluation_pairs),k,generator=evaluation_rng).to(device)
    evaluation_pairs = evaluation_pairs.to(device)
    def evaluate_fixed():
        with torch.no_grad():
            return float(model(evaluation_pairs[:,0],evaluation_pairs[:,1],evaluation_negatives))
    report = [{"Época":0,"SGNS fijo (train)":evaluate_fixed()}]
    if device.type=="cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for epoch in range(1,epochs+1):
        permutation = torch.randperm(len(pairs),generator=order_rng)
        for ids in permutation.split(batch_size):
            batch = pairs[ids].to(device)
            negatives = sample_noise(q,len(batch),k,generator=noise_rng).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(batch[:,0],batch[:,1],negatives)
            loss.backward()
            optimizer.step()
        report.append({"Época":epoch,"SGNS fijo (train)":evaluate_fixed()})
    if device.type=="cuda":
        torch.cuda.synchronize()
    return model,pd.DataFrame(report),time.perf_counter()-started

REAL_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
real_model, real_losses, real_elapsed = train_sgns(real_pairs,q_real,len(real_vocabulary),device=REAL_DEVICE)
display(real_losses)
print("Dispositivo observado:",REAL_DEVICE.type,"Segundos de este entrenamiento:",round(real_elapsed,3))
print("El tiempo no incluye descarga/preparación y no compara CPU contra GPU.")
assert np.isfinite(real_losses["SGNS fijo (train)"]).all()
assert real_losses["SGNS fijo (train)"].iloc[-1] < real_losses["SGNS fijo (train)"].iloc[0]

# --- REAL_INSPECTION ---
# La consulta se elige del vocabulario entrenado, sin insertar palabras externas.
real_query = "empresa" if "empresa" in real_word_to_id else real_vocabulary[1]
real_input_weights = real_model.E_in.weight.detach().cpu().numpy()
print("Vecinos observados de:",real_query)
display(nearest_neighbors(real_input_weights,real_vocabulary,real_query,top_k=8,exclude_ids=(0,)))
print("Estos vecinos de una muestra pequeña no se etiquetan automáticamente como sinónimos.")

# Comprobar cuántas entradas recibieron evidencia como centro y como salida positiva.
input_seen = set(real_pairs[:,0].tolist())
output_seen = set(real_pairs[:,1].tolist())
print("IDs observados como centro:",len(input_seen),"como contexto positivo:",len(output_seen))
print("Filas sin centros positivos conservan su inicialización si no intervienen otros mecanismos.")

# --- NUMERIC_CBOW ---
numeric_contexts = torch.tensor([[1.,0.],[0.,2.]],dtype=torch.float64,requires_grad=True)
cbow_numeric_U = torch.tensor([[1.,0.],[0.,1.],[-1.,0.]],dtype=torch.float64,requires_grad=True)
numeric_h = numeric_contexts.mean(0)
cbow_numeric_logits = cbow_numeric_U @ numeric_h
cbow_numeric_probs = cbow_numeric_logits.softmax(0)
cbow_numeric_loss = F.cross_entropy(cbow_numeric_logits[None,:],torch.tensor([1]))
cbow_numeric_loss.backward()
with torch.no_grad():
    grad_h = cbow_numeric_probs @ cbow_numeric_U-cbow_numeric_U[1]
    expected_context_grad = (grad_h/2).expand_as(numeric_contexts)
assert torch.allclose(numeric_contexts.grad,expected_context_grad,atol=1e-12)
print("h =",numeric_h.detach().numpy(),"logits =",cbow_numeric_logits.detach().numpy())
print("p =",cbow_numeric_probs.detach().numpy(),"pérdida =",float(cbow_numeric_loss.detach()))
print("Gradiente por posición:\n",numeric_contexts.grad.numpy())

# El mismo ID repetido suma los aportes de cada una de sus posiciones.
repeated_layer = nn.Embedding(3,2).double()
repeated_ids = torch.tensor([1,1,2])
repeated_layer(repeated_ids).mean(0).sum().backward()
assert torch.allclose(repeated_layer.weight.grad[1],torch.full((2,),2/3,dtype=torch.float64))
assert torch.allclose(repeated_layer.weight.grad[2],torch.full((2,),1/3,dtype=torch.float64))

# --- CBOW_MODEL ---
class CBOWSoftmax(nn.Module):
    def __init__(self,vocab_size,dim):
        super().__init__()
        self.pad_id = vocab_size  # PAD separado de todos los IDs léxicos.
        self.E_in = nn.Embedding(vocab_size+1,dim,padding_idx=self.pad_id)
        self.E_out = nn.Embedding(vocab_size,dim)
        with torch.no_grad():
            self.E_in.weight.normal_(0.,0.3)
            self.E_in.weight[self.pad_id].zero_()
            self.E_out.weight.normal_(0.,0.3)

    def pool(self,contexts,mask):
        if contexts.ndim!=2 or mask.shape!=contexts.shape:
            raise ValueError("contexts y mask deben tener forma (B,K)")
        mask = mask.to(device=contexts.device,dtype=torch.bool)
        lengths = mask.sum(1)
        if (lengths==0).any():
            raise ValueError("No se puede promediar un contexto vacío")
        embeddings = self.E_in(contexts)
        return (embeddings*mask[:,:,None]).sum(1)/lengths[:,None]

    def forward(self,contexts,mask):
        return self.pool(contexts,mask) @ self.E_out.weight.T

def cbow_batch(sentences,radius,pad_id):
    windows = list(context_windows(sentences,radius))
    if not windows:
        raise ValueError("No hay ventanas con contexto")
    width = max(len(context) for _,_,_,context in windows)
    contexts = torch.full((len(windows),width),pad_id,dtype=torch.long)
    mask = torch.zeros_like(contexts,dtype=torch.bool)
    targets = torch.tensor([center for _,_,center,_ in windows],dtype=torch.long)
    for row,(_,_,_,context) in enumerate(windows):
        contexts[row,:len(context)] = torch.tensor(context)
        mask[row,:len(context)] = True
    return contexts,mask,targets

cbow_contexts,cbow_mask,cbow_targets = cbow_batch(encoded_toy,1,len(vocabulary))
print("Contextos:",tuple(cbow_contexts.shape),"máscara:",tuple(cbow_mask.shape))
print("Posiciones válidas por ejemplo:",cbow_mask.sum(1).tolist())
assert cbow_mask.sum(1).tolist()==[1,2,2,2,2,2,2,2,1]

# --- CBOW_TRAIN ---
def train_toy_cbow(contexts,mask,targets,vocab_size,*,dim=2,epochs=180,lr=0.05,seed=42):
    torch.manual_seed(seed)
    model = CBOWSoftmax(vocab_size,dim)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    snapshots,losses = [],[]
    def record():
        with torch.no_grad():
            snapshots.append(model.E_in.weight[:vocab_size].detach().cpu().numpy().copy())
            losses.append(float(F.cross_entropy(model(contexts,mask),targets)))
    record()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(contexts,mask),targets)
        loss.backward()
        optimizer.step()
        record()
    return model,np.asarray(snapshots),np.asarray(losses)

cbow_model,cbow_history,cbow_losses = train_toy_cbow(cbow_contexts,cbow_mask,cbow_targets,len(vocabulary))
print("CBOW: pérdida inicial/final",cbow_losses[0],cbow_losses[-1])
assert cbow_history.shape == (181,len(vocabulary),2)
assert np.isfinite(cbow_losses).all() and cbow_losses[-1]<cbow_losses[0]
cbow_animation = animate_embeddings(cbow_history,cbow_losses,vocabulary,"gato",title="CBOW: corpus de juguete")
cbow_animation.show()
display(nearest_neighbors(cbow_history[-1],vocabulary,"gato"))

# --- CHECKS ---
# Añadir padding no debe modificar el promedio ni los logits de un contexto.
cbow_probe = CBOWSoftmax(3,2)
plain_context = torch.tensor([[0,1]])
padded_context = torch.tensor([[0,1,cbow_probe.pad_id]])
with torch.no_grad():
    plain_logits = cbow_probe(plain_context,torch.tensor([[True,True]]))
    padded_logits = cbow_probe(padded_context,torch.tensor([[True,True,False]]))
    permuted_logits = cbow_probe(torch.tensor([[1,0]]),torch.tensor([[True,True]]))
assert torch.allclose(plain_logits,padded_logits) and torch.allclose(plain_logits,permuted_logits)
try:
    cbow_probe(torch.tensor([[cbow_probe.pad_id]]),torch.tensor([[False]]))
except ValueError:
    pass
else:
    raise AssertionError("Un contexto vacío debe ser rechazado")

# La pérdida SGNS coincide con BCEWithLogits si se suman los K+1 slots por par.
sgns_probe = SkipGramNegativeSampling(4,3)
centers,positives,negatives = torch.tensor([0,1]),torch.tensor([1,2]),torch.tensor([[2,3],[3,0]])
positive_scores,negative_scores = sgns_probe.scores(centers,positives,negatives)
joined_scores = torch.cat([positive_scores[:,None],negative_scores],dim=1)
joined_labels = torch.zeros_like(joined_scores);joined_labels[:,0]=1
reference_sgns = F.binary_cross_entropy_with_logits(joined_scores,joined_labels,reduction="none").sum(1).mean()
assert torch.allclose(sgns_probe(centers,positives,negatives),reference_sgns)

# Un vocabulario agregado sin ejemplos no convierte esos IDs en centros entrenados.
assert all(frame.name in [step.label for step in sg_animation.layout.sliders[0].steps]
           for frame in sg_animation.frames)
assert sg_animation.frames[0].data[2].x[0]==0
print("Comprobaciones aprobadas: geometría, ventanas, signos y gradientes, SGNS, corpus real, padding y animaciones.")