# Código del notebook en orden. Ejecutar en un entorno IPython/Jupyter.

# --- SETUP ---
from dataclasses import dataclass
from collections import Counter
import importlib.metadata as metadata
import unicodedata
import numpy as np
import pandas as pd
import torch
from torch import nn
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import display

@dataclass(frozen=True)
class Config:
    radius: int = 2
    dimension: int = 2
    x_max: float = 5.0  # Elección para el corpus pequeño; no el valor del artículo.
    alpha: float = 0.75
    epochs: int = 200
    learning_rate: float = 0.05
    seed: int = 42

CFG = Config()
torch.set_num_threads(2)
torch.manual_seed(CFG.seed)
np.random.seed(CFG.seed)
PALETA = {"fondo":"#10131c","panel":"#1c2233","texto":"#e8e7ee",
          "titulo":"#A79Fe3","azul":"#91b9e3","durazno":"#d6a487",
          "dorado":"#d9c58f","violeta":"#a091e3"}
def style_figure(fig, title, height=500):
    fig.update_layout(title=title,height=height,paper_bgcolor=PALETA["fondo"],
                      plot_bgcolor=PALETA["panel"],font={"color":PALETA["texto"]},
                      margin={"l":60,"r":40,"t":85,"b":85})
    fig.update_xaxes(gridcolor="#34394d")
    fig.update_yaxes(gridcolor="#34394d")
    return fig

VERSIONES = {p:metadata.version(p) for p in ("torch","numpy","pandas","plotly")}
display(pd.Series(VERSIONES,name="Versión observada").to_frame())
print("Dispositivo del laboratorio: CPU. Configuración:",CFG)

# --- COUNTS ---
def build_cooccurrence(sentences, radius=2, *, side="both", distance_weighted=True):
    """Devuelve un Counter disperso con claves (centro, contexto).

    Se excluye la posición central, no todas las posiciones con la misma palabra.
    Cada oración conserva sus límites. 'left' usa solo el contexto izquierdo.
    """
    if isinstance(radius,bool) or not isinstance(radius,int) or radius<1:
        raise ValueError("radius debe ser un entero positivo")
    if side not in {"both","left"}:
        raise ValueError("side debe ser 'both' o 'left'")
    result = Counter()
    for sentence in sentences:
        for position,center in enumerate(sentence):
            stop = len(sentence) if side=="both" else position
            for neighbor_position in range(max(0,position-radius),min(stop,position+radius+1)):
                if neighbor_position==position:
                    continue
                distance = abs(position-neighbor_position)
                result[(center,sentence[neighbor_position])] += 1/distance if distance_weighted else 1.0
    return result

tiny_sentences = [["a","b","c"],["a","a"]]
tiny_counts = build_cooccurrence(tiny_sentences,2)
expected_tiny = {("a","b"):1.,("b","a"):1.,("a","c"):0.5,
                 ("c","a"):0.5,("b","c"):1.,("c","b"):1.,("a","a"):2.}
assert dict(tiny_counts)==expected_tiny
assert build_cooccurrence([["a"],["b"]],2)==Counter()
left_counts = build_cooccurrence([["a","b","c"]],2,side="left")
assert left_counts[("b","a")]==1 and left_counts[("a","b")]==0
assert tiny_counts[("a","a")]==2  # Dos posiciones distintas con el mismo ID.
display(pd.DataFrame([(i,j,x) for (i,j),x in sorted(tiny_counts.items())],
                     columns=["Centro","Contexto","Coocurrencia ponderada"]))
row_mass_a = sum(x for (i,j),x in tiny_counts.items() if i=="a")
token_count_a = sum(s.count("a") for s in tiny_sentences)
print("Masa de la fila a:",row_mass_a,"Ocurrencias del token a:",token_count_a)
assert row_mass_a==3.5 and token_count_a==3

# --- MEMORY ---
# Presupuesto aritmético de arrays; no se reserva una matriz de este tamaño.
large_n, example_nnz = 100_000, 1_000_000
dense_bytes = large_n**2*np.dtype("float32").itemsize
coo_arrays_bytes = example_nnz*(2*np.dtype("int64").itemsize+np.dtype("float32").itemsize)
memory_table = pd.DataFrame([
    ["Densa: 100.000 × 100.000, FP32",dense_bytes,dense_bytes/10**9,dense_bytes/2**30],
    ["COO ilustrativo: 1.000.000 de entradas",coo_arrays_bytes,coo_arrays_bytes/10**9,coo_arrays_bytes/2**30]
],columns=["Representación","Bytes de arrays","GB decimales","GiB"])
display(memory_table)
assert dense_bytes==40_000_000_000 and coo_arrays_bytes==20_000_000
print("El presupuesto COO excluye objetos, índices auxiliares y memoria del optimizador.")

# --- RATIOS ---
# Probabilidades REDONDEADAS impresas en la tabla 1 de Pennington et al. (2014).
probe_words = ["solid","gas","water","fashion"]
p_ice = np.array([1.9e-4,6.6e-5,3.0e-3,1.7e-5],dtype=np.float64)
p_steam = np.array([2.2e-5,7.8e-4,2.2e-3,1.8e-5],dtype=np.float64)
ratios_from_printed = p_ice/p_steam
ratios_reported = np.array([8.9,0.085,1.36,0.96])
ratio_table = pd.DataFrame({"Contexto k":probe_words,"P(k|ice), impresa":p_ice,
    "P(k|steam), impresa":p_steam,"Ratio de valores impresos":ratios_from_printed,
    "Ratio reportado en el artículo":ratios_reported,"ln del ratio calculado":np.log(ratios_from_printed)})
display(ratio_table)
assert np.allclose(ratios_from_printed,[95/11,11/130,15/11,17/18])
assert not np.isclose(ratios_from_printed[0],ratios_reported[0])
print("Estas cuatro columnas de contexto no constituyen todo el vocabulario: sus probabilidades no suman 1.")
print("La precisión impresa limita lo que puede reconstruirse de la tabla histórica.")

# --- RATIO_IDENTITY ---
# Ejemplo construido a mano para separar conteos, probabilidades y sesgos.
X_ratio = np.array([[4.,1.,5.],[4.,6.,10.]])
row_totals = X_ratio.sum(1)
P_ratio = X_ratio/row_totals[:,None]
S_ratio = np.log(X_ratio)  # Un ajuste exacto de log-conteos en este ejemplo.
ratio_from_counts = np.exp(S_ratio[0]-S_ratio[1])
ratio_from_probability = P_ratio[0]/P_ratio[1]
corrected_ratio = np.exp(S_ratio[0]-S_ratio[1]-np.log(row_totals[0])+np.log(row_totals[1]))
assert np.allclose(corrected_ratio,ratio_from_probability)
assert ratio_from_counts[0]==1 and ratio_from_probability[0]==2
display(pd.DataFrame({"Contexto":["k0","k1","k2"],"x_ik/x_jk":ratio_from_counts,
                      "P(k|i)/P(k|j)":ratio_from_probability,
                      "Ratio con corrección de totales":corrected_ratio}))
# Producto punto y coseno: la norma también importa.
v = np.array([1.,0.]); u = np.array([2.,0.])
assert np.dot(v,u)==2 and np.dot(v,u)/(np.linalg.norm(v)*np.linalg.norm(u))==1

# --- MODEL ---
def glove_weights(x, *, x_max, alpha):
    if x_max<=0 or not 0<alpha<=1:
        raise ValueError("Se requiere x_max>0 y 0<alpha<=1")
    if not torch.is_floating_point(x) or not torch.isfinite(x).all() or (x<0).any():
        raise ValueError("Los conteos deben ser flotantes, finitos y no negativos")
    return (x/x_max).pow(alpha).clamp(max=1.)

def glove_loss(predictions, counts, *, x_max, alpha, reduction="sum"):
    if predictions.ndim!=1 or predictions.shape!=counts.shape or counts.numel()==0:
        raise ValueError("Se requieren vectores (B,) no vacíos y de igual forma")
    if not torch.isfinite(predictions).all() or not torch.isfinite(counts).all() or (counts<=0).any():
        raise ValueError("La pérdida recibe únicamente conteos positivos y valores finitos")
    terms = glove_weights(counts,x_max=x_max,alpha=alpha)*(predictions-counts.log()).square()
    if reduction=="sum": return terms.sum()
    if reduction=="mean": return terms.mean()  # Divide por el número de pares, no por suma de pesos.
    if reduction=="none": return terms
    raise ValueError("Reducción no reconocida")

class GloVeModel(nn.Module):
    def __init__(self,vocab_size,dimension):
        super().__init__()
        self.center = nn.Embedding(vocab_size,dimension)
        self.context = nn.Embedding(vocab_size,dimension)
        self.center_bias = nn.Embedding(vocab_size,1)
        self.context_bias = nn.Embedding(vocab_size,1)
        with torch.no_grad():
            self.center.weight.uniform_(-0.5/dimension,0.5/dimension)
            self.context.weight.uniform_(-0.5/dimension,0.5/dimension)
            self.center_bias.weight.zero_()
            self.context_bias.weight.zero_()

    def forward(self,centers,contexts):
        if centers.ndim!=1 or contexts.shape!=centers.shape:
            raise ValueError("Los IDs deben tener forma (B,)")
        dot = (self.center(centers)*self.context(contexts)).sum(-1)
        return dot+self.center_bias(centers).squeeze(-1)+self.context_bias(contexts).squeeze(-1)

    def representation(self,choice="sum"):
        if choice=="center": return self.center.weight
        if choice=="context": return self.context.weight
        if choice=="sum": return self.center.weight+self.context.weight
        raise ValueError("Elegir center, context o sum")

# Curva calculada con los MISMOS hiperparámetros utilizados en el entrenamiento.
weight_x = torch.linspace(0,2*CFG.x_max,201,dtype=torch.float64)
weight_y = glove_weights(weight_x,x_max=CFG.x_max,alpha=CFG.alpha)
weight_figure = go.Figure(go.Scatter(x=weight_x.tolist(),y=weight_y.tolist(),
    mode="lines",line={"color":PALETA["azul"],"width":3},name="h(x)"))
weight_figure.add_vline(x=CFG.x_max,line_dash="dash",line_color=PALETA["durazno"],
                       annotation_text=f"x_max={CFG.x_max}")
style_figure(weight_figure,f"Peso h(x): alpha={CFG.alpha}, x_max={CFG.x_max}",420)
weight_figure.update_xaxes(title_text="Coocurrencia ponderada x")
weight_figure.update_yaxes(title_text="Peso del par",range=[0,1.08])
weight_figure.show()
assert weight_y[0]==0 and weight_y[-1]==1
# Demostración de por qué hay que seleccionar antes de aplicar log.
undefined_product = torch.tensor(0.)*torch.log(torch.tensor(0.))
assert torch.isnan(undefined_product)
try:
    glove_loss(torch.tensor([0.]),torch.tensor([0.]),x_max=CFG.x_max,alpha=CFG.alpha)
except ValueError:
    print("Un conteo nulo es rechazado antes del logaritmo.")
else:
    raise AssertionError("Un cero no debe entrar en el objetivo logarítmico")
assert GloVeModel(3,2)(torch.tensor([0]),torch.tensor([1])).shape==(1,)

# --- NUMGRAD ---
numeric_v = torch.tensor([1.,0.],dtype=torch.float64,requires_grad=True)
numeric_u = torch.tensor([0.5,1.],dtype=torch.float64,requires_grad=True)
numeric_b = torch.tensor(0.1,dtype=torch.float64,requires_grad=True)
numeric_c = torch.tensor(-0.2,dtype=torch.float64,requires_grad=True)
numeric_x = torch.tensor([4.],dtype=torch.float64)
numeric_score = numeric_v@numeric_u+numeric_b+numeric_c
numeric_loss = glove_loss(numeric_score[None],numeric_x,x_max=CFG.x_max,alpha=CFG.alpha)
numeric_loss.backward()
with torch.no_grad():
    numeric_residual = numeric_score-numeric_x[0].log()
    numeric_h = glove_weights(numeric_x,x_max=CFG.x_max,alpha=CFG.alpha)[0]
    numeric_scale = 2*numeric_h*numeric_residual
assert torch.allclose(numeric_v.grad,numeric_scale*numeric_u.detach())
assert torch.allclose(numeric_u.grad,numeric_scale*numeric_v.detach())
assert torch.allclose(numeric_b.grad,numeric_scale) and torch.allclose(numeric_c.grad,numeric_scale)
NUMERIC_REPORT = {"x":4.,"score":float(numeric_score.detach()),"ln_x":float(numeric_x.log()),
    "weight":float(numeric_h),"residual":float(numeric_residual),"loss":float(numeric_loss.detach()),
    "gradient_v":numeric_v.grad.tolist(),"gradient_u":numeric_u.grad.tolist(),
    "gradient_b":float(numeric_b.grad),"gradient_c":float(numeric_c.grad)}
display(pd.Series(NUMERIC_REPORT,name="Ejemplo verificable").to_frame())
# Verificación de las cuatro tablas con IDs repetidos: los aportes se suman.
torch.manual_seed(7)
probe = GloVeModel(3,2).double()
ci, cj = torch.tensor([0,0,1]),torch.tensor([1,2,2])
cx = torch.tensor([4.,1.,0.5],dtype=torch.float64)
scores = probe(ci,cj)
probe_loss = glove_loss(scores,cx,x_max=CFG.x_max,alpha=CFG.alpha)
probe_loss.backward()
with torch.no_grad():
    scales = 2*glove_weights(cx,x_max=CFG.x_max,alpha=CFG.alpha)*(scores-cx.log())
    expected_center = torch.zeros_like(probe.center.weight).index_add_(0,ci,scales[:,None]*probe.context(cj))
    expected_context = torch.zeros_like(probe.context.weight).index_add_(0,cj,scales[:,None]*probe.center(ci))
    expected_b = torch.zeros_like(probe.center_bias.weight).index_add_(0,ci,scales[:,None])
    expected_c = torch.zeros_like(probe.context_bias.weight).index_add_(0,cj,scales[:,None])
for actual,expected in [(probe.center.weight.grad,expected_center),(probe.context.weight.grad,expected_context),
                        (probe.center_bias.weight.grad,expected_b),(probe.context_bias.weight.grad,expected_c)]:
    assert torch.allclose(actual,expected,atol=1e-12)
with torch.no_grad():
    original = float(probe.center.weight[0,0]);delta=1e-6
    probe.center.weight[0,0]=original+delta
    high=float(glove_loss(probe(ci,cj),cx,x_max=CFG.x_max,alpha=CFG.alpha))
    probe.center.weight[0,0]=original-delta
    low=float(glove_loss(probe(ci,cj),cx,x_max=CFG.x_max,alpha=CFG.alpha))
    probe.center.weight[0,0]=original
assert np.isclose((high-low)/(2*delta),float(expected_center[0,0]),atol=1e-8)
print("Gradientes de vectores, sesgos, acumulación por ID y diferencia finita: correctos.")

# --- SCORING_DEMO ---
# Aislamos v y mantenemos u y sesgos fijos para estudiar la dirección de SGD.
direction_rows=[]
for target in (3.,1.):
    v_before=np.array([2.,0.]);u_fixed=np.array([1.,0.]);step=0.1
    score_before=float(v_before@u_fixed)
    residual=score_before-target
    v_after=v_before-step*(2*residual*u_fixed)  # h=1, solo v cambia.
    direction_rows.append([target,residual,score_before,float(v_after@u_fixed),
                           float(np.linalg.norm(v_before-u_fixed)),float(np.linalg.norm(v_after-u_fixed))])
direction_table=pd.DataFrame(direction_rows,columns=["Objetivo logarítmico","Residuo","Score antes",'Score después',
                                                     "Distancia antes","Distancia después"])
display(direction_table)
assert direction_rows[0][3]>direction_rows[0][2] and direction_rows[0][5]>direction_rows[0][4]
assert direction_rows[1][3]<direction_rows[1][2] and direction_rows[1][5]<direction_rows[1][4]
print("Subir el producto punto puede aumentar la distancia; bajarlo puede reducirla.")

# --- ADAGRAD ---
# Misma convención que torch.optim.Adagrad, sin decay ni regularización.
eta, epsilon = 0.1,1e-10
parameter=nn.Parameter(torch.tensor([1.,1.],dtype=torch.float64))
optimizer_demo=torch.optim.Adagrad([parameter],lr=eta,eps=epsilon,
                                 lr_decay=0.,weight_decay=0.,initial_accumulator_value=0.)
manual_parameter=parameter.detach().clone();accumulator=torch.zeros_like(manual_parameter)
adagrad_rows=[]
for iteration,gradient in enumerate(([2.,0.5],[2.,0.5],[0.,0.5]),start=1):
    g=torch.tensor(gradient,dtype=torch.float64)
    accumulator+=g.square()
    coefficient=eta/(accumulator.sqrt()+epsilon)
    manual_parameter-=coefficient*g
    optimizer_demo.zero_grad(set_to_none=True);parameter.grad=g.clone();optimizer_demo.step()
    assert torch.allclose(parameter,manual_parameter,atol=1e-12)
    assert torch.allclose(optimizer_demo.state[parameter]['sum'],accumulator)
    for coordinate in range(2):
        adagrad_rows.append([iteration,coordinate,float(g[coordinate]),float(accumulator[coordinate]),
                            float(coefficient[coordinate]),float(parameter[coordinate].detach())])
adagrad_table=pd.DataFrame(adagrad_rows,columns=["Paso","Coordenada","Gradiente","G acumulado","eta/(sqrt(G)+eps)","Parámetro"])
display(adagrad_table)

# --- SYMMETRY ---
# Contraejemplo exacto: datos simétricos, tablas diferentes, pérdida cero.
sym_X=np.array([[2.,3.],[3.,4.]])
sym_V=np.eye(2);sym_U=np.log(sym_X).T
assert np.allclose(sym_V@sym_U.T,np.log(sym_X))
assert not np.allclose(sym_V,sym_U)
sym_A=np.diag([2.,0.5])
sym_V2=sym_V@sym_A;sym_U2=sym_U@np.linalg.inv(sym_A).T
assert np.allclose(sym_V2@sym_U2.T,sym_V@sym_U.T)
def cosine_pair(x,y):
    denominator=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/denominator) if denominator>0 else np.nan
sum_before,sum_after=sym_V+sym_U,sym_V2+sym_U2
cos_before=cosine_pair(sum_before[0],sum_before[1])
cos_after=cosine_pair(sum_after[0],sum_after[1])
assert not np.isclose(cos_before,cos_after)
display(pd.DataFrame({"Transformación":["Original","Cambio de escala"],
                      "Error de ajuste":[0.,float(np.abs(sym_V2@sym_U2.T-np.log(sym_X)).max())],
                      "Coseno entre sumas":[cos_before,cos_after]}))
print("La puntuación puede conservarse con tablas y cosenos distintos.")

# --- CORPUS ---
corpus = [
    "el hielo es agua sólida y fría",
    "el vapor es agua en estado gaseoso y caliente",
    "el hielo y el vapor son estados del agua",
    "el gato es un animal doméstico y peludo",
    "el perro es un animal doméstico y leal",
    "el gato y el perro son animales peludos"
]
def normalize_sentence(text):
    return unicodedata.normalize("NFC",text).lower().split()

sentences = [normalize_sentence(text) for text in corpus]
assert normalize_sentence("FRI\u0301A") == ["fría"]
vocabulary = sorted({word for sentence in sentences for word in sentence})
word_to_id = {word:i for i,word in enumerate(vocabulary)}
cooccurrences = build_cooccurrence(sentences,CFG.radius)
ordered_pairs = sorted(cooccurrences,key=lambda pair:(word_to_id[pair[0]],word_to_id[pair[1]]))
i_tensor = torch.tensor([word_to_id[i] for i,j in ordered_pairs],dtype=torch.long)
j_tensor = torch.tensor([word_to_id[j] for i,j in ordered_pairs],dtype=torch.long)
x_tensor = torch.tensor([cooccurrences[pair] for pair in ordered_pairs],dtype=torch.float64)
assert len(x_tensor)>0 and (x_tensor>0).all()
assert all(cooccurrences[(j,i)]==value for (i,j),value in cooccurrences.items())
DATA_REPORT = {"oraciones":len(sentences),"tokens":sum(map(len,sentences)),
               "vocabulario":len(vocabulary),"pares_ordenados_positivos":len(x_tensor),
               "celdas_posibles":len(vocabulary)**2,"masa_total":float(x_tensor.sum()),
               "radio":CFG.radius,"distancia_inversa":True,"simetrica":True}
display(pd.Series(DATA_REPORT,name="Datos observados").to_frame())
display(pd.DataFrame([(i,j,cooccurrences[(i,j)]) for i,j in ordered_pairs[:12]],
                     columns=["Centro","Contexto","x_ij"]))
# La matriz densa se crea SOLO para mostrar este corpus diminuto.
X_small = np.zeros((len(vocabulary),len(vocabulary)),dtype=np.float64)
X_small[i_tensor.numpy(),j_tensor.numpy()] = x_tensor.numpy()
assert np.array_equal(X_small,X_small.T)

# --- HEATMAP ---
heatmap = go.Figure(go.Heatmap(z=X_small.tolist(),x=vocabulary,y=vocabulary,
    colorscale=[[0,PALETA["panel"]],[0.5,PALETA["azul"]],[1,PALETA["dorado"]]],
    colorbar={"title":"x_ij"},
    hovertemplate="Centro: %{y}<br>Contexto: %{x}<br>Conteo ponderado: %{z:.3f}<extra></extra>"))
style_figure(heatmap,"Coocurrencias observadas: corpus didáctico, radio 2",750)
heatmap.update_xaxes(title_text="Contexto j",tickangle=-50)
heatmap.update_yaxes(title_text="Centro i",autorange="reversed")
heatmap.show()

# --- TRAIN ---
def train_glove(centers,contexts,counts,vocab_size,config=CFG):
    torch.manual_seed(config.seed)
    model=GloVeModel(vocab_size,config.dimension).double()
    optimizer=torch.optim.Adagrad(model.parameters(),lr=config.learning_rate,
                                  eps=1e-10,initial_accumulator_value=0.,lr_decay=0.,weight_decay=0.)
    snapshots,losses=[],[]
    def record():
        with torch.no_grad():
            snapshots.append(model.representation('sum').cpu().numpy().copy())
            losses.append(float(glove_loss(model(centers,contexts),counts,
                                          x_max=config.x_max,alpha=config.alpha)))
    record()  # Época 0: antes de la primera actualización.
    for _ in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        loss=glove_loss(model(centers,contexts),counts,x_max=config.x_max,alpha=config.alpha)
        loss.backward();optimizer.step()
        record()  # Pesos y pérdida del MISMO estado posterior al paso.
    return model,np.asarray(snapshots),np.asarray(losses)

model,vector_history,loss_history=train_glove(i_tensor,j_tensor,x_tensor,len(vocabulary))
print("J suma inicial:",loss_history[0],"J suma final:",loss_history[-1])
print("Historial:",vector_history.shape,"(estados, vocabulario, dimensión)")
assert vector_history.shape==(CFG.epochs+1,len(vocabulary),CFG.dimension)
assert np.isfinite(loss_history).all() and loss_history[-1]<loss_history[0]

# --- ANIMATION ---
def animate_glove(history,losses,labels,selected_words,*,stride=5):
    history,losses=np.asarray(history),np.asarray(losses)
    if history.ndim!=3 or history.shape[2]!=2 or history.shape[:2]!=(len(losses),len(labels)):
        raise ValueError("Se esperan estados (épocas+1,vocabulario,2) y pérdidas correspondientes")
    if not np.isfinite(history).all() or not np.isfinite(losses).all() or stride<1:
        raise ValueError("Los datos deben ser finitos y stride positivo")
    ids=[labels.index(word) for word in selected_words]
    if len(set(ids))!=len(ids) or not ids:
        raise ValueError("Elegir palabras distintas y presentes")
    steps=sorted(set(range(0,len(losses),stride))|{len(losses)-1})
    fig=make_subplots(rows=1,cols=2,column_widths=[0.65,0.35],
                     subplot_titles=["Suma centro + contexto: componentes entrenadas","J: suma sobre pares positivos"])
    def traces_at(epoch):
        points=history[epoch,ids,:];lines_x,lines_y=[],[]
        for x,y in points:
            lines_x += [0.,float(x),None];lines_y += [0.,float(y),None]
        return [go.Scatter(x=lines_x,y=lines_y,mode="lines",line={"color":PALETA["azul"],"width":1},
                           showlegend=False,hoverinfo="skip"),
                go.Scatter(x=points[:,0].tolist(),y=points[:,1].tolist(),mode="markers",
                           text=selected_words,marker={"size":12,"color":PALETA["durazno"]},
                           hovertemplate="%{text}<br>x=%{x:.3f}<br>y=%{y:.3f}<extra></extra>",showlegend=False),
                go.Scatter(x=list(range(epoch+1)),y=losses[:epoch+1].tolist(),mode="lines",
                           line={"color":PALETA["dorado"],"width":3},showlegend=False)]
    initial=traces_at(0)
    fig.add_trace(initial[0],row=1,col=1);fig.add_trace(initial[1],row=1,col=1);fig.add_trace(initial[2],row=1,col=2)
    fig.frames=[go.Frame(name=str(epoch),data=traces_at(epoch),traces=[0,1,2],
                         layout={"title":{"text":f"GloVe didáctico · época {epoch}"}}) for epoch in steps]
    opts={"mode":"immediate","frame":{"duration":80,"redraw":True},"transition":{"duration":0}}
    style_figure(fig,"GloVe didáctico · época 0",640)
    fig.update_layout(margin={"l":60,"r":35,"t":90,"b":125},
        updatemenus=[{"type":"buttons","showactive":False,"x":0,"y":-0.16,
                      "buttons":[{"label":"Reproducir","method":"animate","args":[None,{**opts,"fromcurrent":True}]},
                                 {"label":"Pausar","method":"animate","args":[[None],{"mode":"immediate","frame":{"duration":0,"redraw":False}}]}]}],
        sliders=[{"x":0.22,"len":0.76,"y":-0.16,"active":0,"currentvalue":{"prefix":"Época: "},
                  "steps":[{"label":str(epoch),"method":"animate","args":[[str(epoch)],opts]} for epoch in steps]}])
    bound=float(np.abs(history[:,ids,:]).max())+0.5
    fig.update_xaxes(title_text="Componente 0",range=[-bound,bound],row=1,col=1)
    fig.update_yaxes(title_text="Componente 1",range=[-bound,bound],scaleanchor="x",scaleratio=1,row=1,col=1)
    fig.update_xaxes(title_text="Época (0 = inicial)",range=[0,len(losses)-1],row=1,col=2)
    fig.update_yaxes(title_text="J suma",range=[0,float(losses.max())*1.08],row=1,col=2)
    return fig

selected_words=[w for w in ["hielo","vapor","agua","gato","perro","animal","caliente","fría"] if w in word_to_id]
animation=animate_glove(vector_history,loss_history,vocabulary,selected_words)
animation.show()
assert animation.frames[0].name=='0' and animation.frames[-1].name==str(CFG.epochs)

# --- INSPECTION ---
def nearest_neighbors(vectors,labels,query,top_k=6):
    matrix=np.asarray(vectors,dtype=np.float64)
    if query not in labels or matrix.ndim!=2 or len(matrix)!=len(labels):
        raise ValueError("Consulta, etiquetas y vectores no compatibles")
    index=labels.index(query);norms=np.linalg.norm(matrix,axis=1)
    if norms[index]==0: raise ValueError("La consulta tiene norma cero")
    denominators=norms*norms[index]
    cosines=np.divide(matrix@matrix[index],denominators,out=np.full(len(labels),np.nan),where=denominators>0)
    candidates=[i for i in range(len(labels)) if i!=index and np.isfinite(cosines[i])]
    selected=sorted(candidates,key=lambda i:(-cosines[i],labels[i]))[:top_k]
    return pd.DataFrame({"Palabra":[labels[i] for i in selected],"Coseno":[cosines[i] for i in selected]})

display(nearest_neighbors(vector_history[-1],vocabulary,"hielo"))
with torch.no_grad():
    final_scores=model(i_tensor,j_tensor)
    final_residuals=final_scores-x_tensor.log()
    final_terms=glove_loss(final_scores,x_tensor,x_max=CFG.x_max,alpha=CFG.alpha,reduction="none")
residual_table=pd.DataFrame({"Centro":[vocabulary[i] for i in i_tensor.tolist()],
    "Contexto":[vocabulary[j] for j in j_tensor.tolist()],"x":x_tensor.tolist(),
    "ln(x)":x_tensor.log().tolist(),"Predicción":final_scores.tolist(),
    "Residuo":final_residuals.tolist(),"Contribución a J":final_terms.tolist()})
display(residual_table.sort_values('Contribución a J',ascending=False).head(10))
print("Estos resultados describen ajuste e inspección del corpus pequeño; no miden calidad semántica general.")

# --- CHECKS ---
# La última pérdida debe corresponder a los últimos pesos, no al estado anterior.
assert np.isclose(float(final_terms.sum()),loss_history[-1],rtol=1e-12)
assert np.allclose(vector_history[-1],model.representation('sum').detach().numpy())
# Reconstruir la inicialización con la misma semilla verifica la verdadera época cero.
torch.manual_seed(CFG.seed)
initial_probe=GloVeModel(len(vocabulary),CFG.dimension).double()
assert np.array_equal(vector_history[0],initial_probe.representation('sum').detach().numpy())
with torch.no_grad():
    initial_loss=float(glove_loss(initial_probe(i_tensor,j_tensor),x_tensor,x_max=CFG.x_max,alpha=CFG.alpha))
assert initial_loss==loss_history[0]
assert [f.name for f in animation.frames]==[step.label for step in animation.layout.sliders[0].steps]
assert animation.frames[0].data[2].x[0]==0
assert animation.frames[-1].data[2].x[-1]==CFG.epochs
# Suma y media se relacionan por el número de pares; no cambiar la convención sin indicarlo.
assert torch.allclose(glove_loss(final_scores,x_tensor,x_max=CFG.x_max,alpha=CFG.alpha,reduction='mean')*len(x_tensor),final_terms.sum())
print("Comprobaciones aprobadas: conteos, ratios, pesos, gradientes, AdaGrad, simetría, entrenamiento y animación.")