# Código en orden. Ejecutar en IPython/Jupyter.

# --- SETUP ---
from pathlib import Path
from dataclasses import dataclass
from collections import Counter,defaultdict
import importlib.metadata as metadata
import unicodedata
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from IPython.display import display
import plotly.graph_objects as go

@dataclass(frozen=True)
class Config:
    min_n:int=3
    max_n:int=6
    bucket:int=4096
    radius:int=2
    dimension:int=32
    negatives:int=5
    noise_power:float=0.5
    epochs:int=60
    batch_size:int=64
    learning_rate:float=0.03
    seed:int=42

CFG=Config()
torch.manual_seed(CFG.seed);np.random.seed(CFG.seed);torch.set_num_threads(2)
PALETA={'fondo':'#10131c','panel':'#1c2233','texto':'#e8e7ee','titulo':'#A79Fe3',
        'azul':'#91b9e3','durazno':'#d6a487','dorado':'#d9c58f'}
def style_figure(fig,title,height=500):
    fig.update_layout(title=title,height=height,paper_bgcolor=PALETA['fondo'],
        plot_bgcolor=PALETA['panel'],font={'color':PALETA['texto']},margin={'l':70,'r':40,'t':85,'b':80})
    fig.update_xaxes(gridcolor='#34394d');fig.update_yaxes(gridcolor='#34394d')
    return fig
VERSIONES={p:metadata.version(p) for p in ['torch','numpy','pandas','plotly']}
display(pd.Series(VERSIONES,name='Versión observada').to_frame())
print('Laboratorio en CPU. Configuración:',CFG)

# --- NGRAMS ---
def normalize_word(word):
    return unicodedata.normalize('NFC',word).lower()

def character_ngrams(word,min_n=3,max_n=6):
    """Lista por posición inicial y longitud; conserva ocurrencias repetidas.

    Cuenta caracteres Unicode, no bytes UTF-8. No incorpora el ID léxico.
    El símbolo de fin de línea </s> se trata aparte, como en el diccionario nativo.
    """
    if min_n<1 or max_n<min_n:
        raise ValueError('Se requiere 1 <= min_n <= max_n')
    if not word or word=='</s>':return []
    extended='<'+word+'>'
    result=[]
    for start in range(len(extended)):
        for length in range(min_n,max_n+1):
            end=start+length
            if end>len(extended):break
            if length==1 and (start==0 or end==len(extended)):continue
            result.append(extended[start:end])
    return result

gato_ngrams=character_ngrams('gato',3,6)
assert gato_ngrams==['<ga','<gat','<gato','<gato>','gat','gato','gato>','ato','ato>','to>']
assert character_ngrams('gato',3,3)==['<ga','gat','ato','to>']
assert len(character_ngrams('gato',3,5))==9
assert Counter(character_ngrams('aaaa',3,6))['aaa']==2
assert normalize_word('NIN\u0303O')=='niño'
ngram_count_table=pd.DataFrame([
    [w,len(w),len(character_ngrams(w,3,5)),len(character_ngrams(w,3,6)),
     len(set(character_ngrams(w,3,6)))] for w in ['y','sol','gato','jugador','aaaa']
],columns=['Palabra','Caracteres','Ocurrencias n=3..5','Ocurrencias n=3..6','Cadenas distintas 3..6'])
display(ngram_count_table)
display(pd.DataFrame({'Ocurrencia':range(len(gato_ngrams)),'N-grama':gato_ngrams}))

# --- HASHING ---
def fasttext_hash(text):
    """Hash compatible con la convención histórica signed-int8 de fastText."""
    value=2166136261
    for byte in text.encode('utf-8'):
        signed_byte=byte if byte<128 else byte-256
        value=((value^(signed_byte & 0xffffffff))*16777619)&0xffffffff
    return value

def feature_ids(word,word_to_id,*,bucket,min_n=3,max_n=6):
    if bucket<1:raise ValueError('bucket debe ser positivo')
    ids=[word_to_id[word]] if word in word_to_id else []
    nwords=len(word_to_id)
    ids.extend(nwords+fasttext_hash(g)%bucket for g in character_ngrams(word,min_n,max_n))
    return ids

assert fasttext_hash('')==2166136261
assert fasttext_hash('a')==3826002220
tiny_lexicon={'gato':0}
assert feature_ids('gato',tiny_lexicon,bucket=4096)[0]==0
assert len(feature_ids('gato',tiny_lexicon,bucket=4096))==11
assert len(feature_ids('gatunos',tiny_lexicon,bucket=4096))==len(character_ngrams('gatunos'))
assert feature_ids('a',{},bucket=1,min_n=5,max_n=6)==[]
# Con bucket=1 todas las ocurrencias comparten fila; no se eliminan repeticiones.
assert feature_ids('aaaa',{},bucket=1)==[0]*len(character_ngrams('aaaa'))
display(pd.DataFrame({'N-grama':gato_ngrams,
                     'Hash uint32':[fasttext_hash(g) for g in gato_ngrams],
                     'Bucket':[fasttext_hash(g)%CFG.bucket for g in gato_ngrams]}))

# --- CORPUS ---
corpus=[
 'el gato juega en el jardín con el perro pequeño',
 'el perro salta y corre felizmente por el campo',
 'un gato jugando duerme en el sofá cálido',
 'los perros y gatos son animales domésticos amigables',
 'el niño juega con su perro juguetón en el parque',
 'los gatos duermen todo el día bajo la luz del sol',
 'un perro guardián corre rápidamente hacia el jardín',
 'el jugador entrena jugando fútbol en la cancha'
]
sentences=[normalize_word(line).split() for line in corpus]
word_counts=Counter(w for sentence in sentences for w in sentence)
vocabulary=sorted(word_counts)
word_to_id={w:i for i,w in enumerate(vocabulary)}
word_features=[feature_ids(w,word_to_id,bucket=CFG.bucket,min_n=CFG.min_n,max_n=CFG.max_n) for w in vocabulary]
exact_seen_ngrams={g for w in vocabulary for g in character_ngrams(w,CFG.min_n,CFG.max_n)}
bucket_to_strings=defaultdict(set)
for gram in exact_seen_ngrams:bucket_to_strings[fasttext_hash(gram)%CFG.bucket].add(gram)
def skipgram_pairs(sentences,word_to_id,radius=2):
    for sentence in sentences:
        ids=[word_to_id[w] for w in sentence]
        for position,center in enumerate(ids):
            for other in range(max(0,position-radius),min(len(ids),position+radius+1)):
                if other!=position:yield center,ids[other]
pairs=list(skipgram_pairs(sentences,word_to_id,CFG.radius))
assert list(skipgram_pairs([['a'],['b']],{'a':0,'b':1},2))==[]
assert list(skipgram_pairs([['a','a']],{'a':0},1))==[(0,0),(0,0)]
input_seen_ids={row for center,_ in pairs for row in word_features[center]}
DATA_REPORT={'oraciones':len(sentences),'tokens':sum(map(len,sentences)),
 'palabras':len(vocabulary),'pares':len(pairs),'cadenas_ngram_distintas':len(exact_seen_ngrams),
 'buckets_ocupados':len(bucket_to_strings),'buckets_con_colisiones':sum(len(s)>1 for s in bucket_to_strings.values()),
 'filas_entrada_asignadas':len(vocabulary)+CFG.bucket,'radio':CFG.radius}
display(pd.Series(DATA_REPORT,name='Datos observados').to_frame())
memory_bytes=(CFG.bucket+2*len(vocabulary))*CFG.dimension*4
print('Bytes FP32 de las dos tablas de pesos:',memory_bytes,'; no incluye gradientes ni estado de AdamW.')

# --- PACKING ---
def pack_feature_lists(bags):
    if not bags or any(len(bag)==0 for bag in bags):
        raise ValueError('El lote debe contener bolsas no vacías')
    flat=[];offsets=[0]
    for bag in bags:
        flat.extend(bag);offsets.append(len(flat))
    return torch.tensor(flat,dtype=torch.long),torch.tensor(offsets,dtype=torch.long)

# IDs ilustrativos, no una extracción abreviada atribuida a palabras reales.
example_bags=[[10,15,22],[44,12,8,9],[3,5]]
example_flat,example_offsets=pack_feature_lists(example_bags)
assert example_offsets.tolist()==[0,3,7,9]
assert example_flat.tolist()==[10,15,22,44,12,8,9,3,5]
table_weights=torch.arange(100,dtype=torch.float64).reshape(50,2)/10
mean_result=F.embedding_bag(example_flat,table_weights,example_offsets,mode='mean',include_last_offset=True)
sum_result=F.embedding_bag(example_flat,table_weights,example_offsets,mode='sum',include_last_offset=True)
lengths=example_offsets.diff()
assert torch.allclose(sum_result,mean_result*lengths[:,None])
display(pd.DataFrame({'Bolsa':range(3),'Inicio':example_offsets[:-1].tolist(),
                     'Fin exclusivo':example_offsets[1:].tolist(),'Longitud':lengths.tolist()}))
print('Flat:',example_flat.tolist(),'Offsets con final:',example_offsets.tolist())

# --- DATASET ---
class SubwordPairs(Dataset):
    def __init__(self,pairs,features):self.pairs=list(pairs);self.features=features
    def __len__(self):return len(self.pairs)
    def __getitem__(self,index):
        center,positive=self.pairs[index]
        return self.features[center],positive

def collate_pairs(batch):
    flat,offsets=pack_feature_lists([features for features,_ in batch])
    positives=torch.tensor([positive for _,positive in batch],dtype=torch.long)
    return flat,offsets,positives

dataset=SubwordPairs(pairs,word_features)
probe_loader=DataLoader(dataset,batch_size=3,shuffle=False,num_workers=0,collate_fn=collate_pairs)
probe_flat,probe_offsets,probe_positives=next(iter(probe_loader))
assert len(probe_offsets)==len(probe_positives)+1 and probe_offsets[-1]==len(probe_flat)
print('Formas del lote:',tuple(probe_flat.shape),tuple(probe_offsets.shape),tuple(probe_positives.shape))

# --- NOISE ---
def noise_distribution(counts,power=0.5):
    counts=torch.as_tensor(counts,dtype=torch.float64)
    if counts.ndim!=1 or (counts<0).any() or counts.sum()<=0 or not math.isfinite(power) or power<=0:
        raise ValueError('Se requiere un vector no negativo con masa y exponente positivo')
    weights=counts.pow(power)
    return weights/weights.sum()

def sample_negatives(q,positives,k,*,generator):
    if k<1 or positives.ndim!=1:raise ValueError('Se requiere K>=1 y positivos (B,)')
    weights=q.expand(len(positives),-1).clone()
    weights.scatter_(1,positives[:,None],0.)  # Se rechaza únicamente el objetivo positivo.
    if (weights.sum(1)<=0).any():raise ValueError('No hay candidato negativo distinto del positivo')
    return torch.multinomial(weights,k,replacement=True,generator=generator)

q=noise_distribution([word_counts[w] for w in vocabulary],CFG.noise_power)
assert torch.allclose(noise_distribution([16,1],0.5),torch.tensor([.8,.2],dtype=torch.float64))
assert torch.allclose(noise_distribution([16,1],.75),torch.tensor([8/9,1/9],dtype=torch.float64))
noise_probe=sample_negatives(torch.tensor([.8,.2],dtype=torch.float64),torch.tensor([0]),5,
                             generator=torch.Generator().manual_seed(3))
assert noise_probe.tolist()==[[1,1,1,1,1]]
try:sample_negatives(torch.tensor([1.]),torch.tensor([0]),1,generator=torch.Generator())
except ValueError:pass
else:raise AssertionError('Un vocabulario unitario no admite este rechazo')
print('Exponente del laboratorio:',CFG.noise_power,'; se permiten negativos repetidos y la palabra central.')

# --- MODEL ---
class SubwordSGNS(nn.Module):
    def __init__(self,input_rows,word_rows,dimension):
        super().__init__()
        self.input=nn.EmbeddingBag(input_rows,dimension,mode='mean',include_last_offset=True)
        self.output=nn.Embedding(word_rows,dimension)
        with torch.no_grad():
            self.input.weight.uniform_(-1/dimension,1/dimension)
            self.output.weight.zero_()

    def scores(self,flat,offsets,positives,negatives):
        if positives.ndim!=1 or negatives.ndim!=2 or len(offsets)!=len(positives)+1 or len(negatives)!=len(positives):
            raise ValueError('Formas esperadas: offsets B+1, positivos B, negativos B×K')
        hidden=self.input(flat,offsets)
        positive=(hidden*self.output(positives)).sum(-1)
        negative=torch.bmm(self.output(negatives),hidden.unsqueeze(-1)).squeeze(-1)
        return positive,negative

    def forward(self,flat,offsets,positives,negatives):
        positive,negative=self.scores(flat,offsets,positives,negatives)
        return -(F.logsigmoid(positive)+F.logsigmoid(-negative).sum(-1)).mean()

    def compose(self,ids):
        if not ids:return self.input.weight.new_zeros(self.input.embedding_dim)
        flat,offsets=pack_feature_lists([ids])
        device=self.input.weight.device
        return self.input(flat.to(device),offsets.to(device)).squeeze(0)

small_model=SubwordSGNS(5,3,2)
small_flat,small_offsets=pack_feature_lists([[0,1]])
positive_scores,negative_scores=small_model.scores(small_flat,small_offsets,torch.tensor([1]),torch.tensor([[2]]))
assert positive_scores.shape==(1,) and negative_scores.shape==(1,1)
assert torch.allclose(small_model(small_flat,small_offsets,torch.tensor([1]),torch.tensor([[2]])),torch.tensor(2*math.log(2)))

# --- GRADIENTS ---
# Ejemplo numérico: el ID 0 aparece dos veces entre tres ocurrencias de entrada.
gradient_model=SubwordSGNS(4,3,2).double()
with torch.no_grad():
    gradient_model.input.weight.copy_(torch.tensor([[1.,0.],[0.,2.],[2.,2.],[0.,0.]],dtype=torch.float64))
    gradient_model.output.weight.copy_(torch.tensor([[0.,0.],[1.,0.],[0.,1.]],dtype=torch.float64))
flat,offsets=pack_feature_lists([[0,0,1]])
positive,negative=torch.tensor([1]),torch.tensor([[2]])
positive_score,negative_score=gradient_model.scores(flat,offsets,positive,negative)
numeric_loss=gradient_model(flat,offsets,positive,negative)
numeric_loss.backward()
with torch.no_grad():
    hidden=gradient_model.input(flat,offsets).squeeze(0)
    grad_h=(positive_score.sigmoid()[0]-1)*gradient_model.output.weight[1]+negative_score.sigmoid()[0,0]*gradient_model.output.weight[2]
assert torch.allclose(gradient_model.input.weight.grad[0],grad_h*2/3,atol=1e-12)
assert torch.allclose(gradient_model.input.weight.grad[1],grad_h/3,atol=1e-12)
assert torch.allclose(gradient_model.input.weight.grad[2],torch.zeros(2,dtype=torch.float64))
assert gradient_model.output.weight.grad[2].abs().sum()>0
NUMERIC_REPORT={'hidden':hidden.tolist(),'positive_score':float(positive_score.detach()[0]),
 'negative_score':float(negative_score.detach()[0,0]),'loss':float(numeric_loss.detach()),
 'gradient_hidden':grad_h.tolist(),'gradient_row_repeated':gradient_model.input.weight.grad[0].tolist(),
 'gradient_row_single':gradient_model.input.weight.grad[1].tolist()}
display(pd.Series(NUMERIC_REPORT,name='Comprobación numérica').to_frame())
scores=torch.cat([positive_score[:,None],negative_score],1)
labels=torch.tensor([[1.,0.]],dtype=torch.float64)
assert torch.allclose(numeric_loss,F.binary_cross_entropy_with_logits(scores,labels,reduction='none').sum(1).mean())
with torch.no_grad():
    original=float(gradient_model.input.weight[0,0]);delta=1e-6
    gradient_model.input.weight[0,0]=original+delta;high=float(gradient_model(flat,offsets,positive,negative))
    gradient_model.input.weight[0,0]=original-delta;low=float(gradient_model(flat,offsets,positive,negative))
    gradient_model.input.weight[0,0]=original
assert np.isclose((high-low)/(2*delta),float(gradient_model.input.weight.grad[0,0]),atol=1e-8)

# --- TRAIN ---
def train_subword_model(dataset,q,config=CFG):
    torch.manual_seed(config.seed)
    model=SubwordSGNS(len(q)+config.bucket,len(q),config.dimension)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=0.)
    order_rng=torch.Generator().manual_seed(config.seed+1)
    noise_rng=torch.Generator().manual_seed(config.seed+2)
    evaluation_rng=torch.Generator().manual_seed(config.seed+3)
    loader=DataLoader(dataset,batch_size=config.batch_size,shuffle=True,generator=order_rng,
                      num_workers=0,collate_fn=collate_pairs)
    evaluation=collate_pairs([dataset[i] for i in range(min(256,len(dataset)))])
    evaluation_negatives=sample_negatives(q,evaluation[2],config.negatives,generator=evaluation_rng)
    def evaluate():
        with torch.no_grad():return float(model(*evaluation,evaluation_negatives))
    history=[{'Época':0,'SGNS fijo (train)':evaluate(),'Media online ponderada':np.nan}]
    initial_input=model.input.weight.detach().clone()
    for epoch in range(1,config.epochs+1):
        weighted_loss=0.;examples=0
        for flat,offsets,positives in loader:
            negatives=sample_negatives(q,positives,config.negatives,generator=noise_rng)
            optimizer.zero_grad(set_to_none=True)
            loss=model(flat,offsets,positives,negatives)
            loss.backward();optimizer.step()
            weighted_loss+=float(loss.detach())*len(positives);examples+=len(positives)
        history.append({'Época':epoch,'SGNS fijo (train)':evaluate(),'Media online ponderada':weighted_loss/examples})
    return model,pd.DataFrame(history),initial_input

model,training_history,initial_input=train_subword_model(dataset,q)
display(training_history.iloc[[0,1,10,-1]])
assert np.isfinite(training_history['SGNS fijo (train)']).all()
assert training_history['SGNS fijo (train)'].iloc[-1]<training_history['SGNS fijo (train)'].iloc[0]
unused_ids=sorted(set(range(len(vocabulary)+CFG.bucket))-input_seen_ids)
assert torch.equal(initial_input[unused_ids],model.input.weight.detach()[unused_ids])
print('Filas de entrada nunca utilizadas que conservaron la inicialización:',len(unused_ids))

# --- OOV ---
def get_vector(word,model):
    word=normalize_word(word)
    ids=feature_ids(word,word_to_id,bucket=CFG.bucket,min_n=CFG.min_n,max_n=CFG.max_n)
    with torch.no_grad():return model.compose(ids).detach().cpu().numpy()

def oov_diagnostics(word):
    word=normalize_word(word)
    grams=character_ngrams(word,CFG.min_n,CFG.max_n)
    known=sum(g in exact_seen_ngrams for g in grams)
    bucket_seen=sum(fasttext_hash(g)%CFG.bucket in bucket_to_strings for g in grams)
    return {'Palabra':word,'En vocabulario':word in word_to_id,'Ocurrencias n-gramas':len(grams),
            'Cadenas vistas':known,'Ocurrencias con bucket visto':bucket_seen,
            'Cobertura exacta':known/len(grams) if grams else np.nan,
            'Norma del vector':float(np.linalg.norm(get_vector(word,model)))}

analysis_words=['juega','juegan','jugador','jugando','perro','perros','perrito','gato','gatos']
oov_table=pd.DataFrame([oov_diagnostics(w) for w in analysis_words+['qzxvñ','']])
display(oov_table)
assert 'juegan' not in word_to_id and 'juega' in word_to_id
assert all(oov_diagnostics(w)['Ocurrencias con bucket visto']>=oov_diagnostics(w)['Cadenas vistas'] for w in analysis_words)
assert np.array_equal(get_vector('',model),np.zeros(CFG.dimension))
def cosine_matrix(vectors):
    matrix=np.asarray(vectors,dtype=np.float64)
    norms=np.linalg.norm(matrix,axis=1);denominators=norms[:,None]*norms[None,:]
    return np.divide(matrix@matrix.T,denominators,out=np.full(denominators.shape,np.nan),where=denominators>0)
assert np.isnan(cosine_matrix(np.array([[0.,0.],[1.,0.]]))[0]).all()

# --- PLOTS ---
analysis_vectors=np.stack([get_vector(w,model) for w in analysis_words])
centered=analysis_vectors-analysis_vectors.mean(0)
_,singular,right_vectors=np.linalg.svd(centered,full_matrices=False)
pca_coordinates=centered@right_vectors[:2].T
pca_explained=float((singular[:2]**2).sum()/(singular**2).sum())
cosines=cosine_matrix(analysis_vectors)
curve=go.Figure(go.Scatter(x=training_history['Época'].tolist(),y=training_history['SGNS fijo (train)'].tolist(),
                           mode='lines',line={'color':PALETA['dorado'],'width':3}))
style_figure(curve,'SGNS con pares y negativos de evaluación fijos (train)')
curve.update_xaxes(title_text='Época (0 = inicial)');curve.update_yaxes(title_text='Pérdida media por par')
pca_plot=go.Figure(go.Scatter(x=pca_coordinates[:,0].tolist(),y=pca_coordinates[:,1].tolist(),mode='markers',
    text=[w+(' (OOV)' if w not in word_to_id else '') for w in analysis_words],
    marker={'size':13,'color':PALETA['azul'],'symbol':['circle' if w in word_to_id else 'diamond' for w in analysis_words]},
    hovertemplate='%{text}<br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<extra></extra>'))
style_figure(pca_plot,f'PCA del conjunto mostrado · varianza en dos componentes: {pca_explained:.1%}')
pca_plot.update_xaxes(title_text='Componente principal 1');pca_plot.update_yaxes(title_text='Componente principal 2',scaleanchor='x',scaleratio=1)
cosine_plot=go.Figure(go.Heatmap(z=cosines.tolist(),x=analysis_words,y=analysis_words,zmin=-1,zmax=1,
    colorscale=[[0,PALETA['azul']],[.5,PALETA['panel']],[1,PALETA['durazno']]],
    hovertemplate='%{y} / %{x}<br>Coseno=%{z:.4f}<extra></extra>'))
style_figure(cosine_plot,'Coseno en la dimensión original: no correlación estadística',650)
cosine_plot.update_yaxes(autorange='reversed')

contribution_word='gato'
contribution_grams=character_ngrams(contribution_word,CFG.min_n,CFG.max_n)
contribution_labels=['ID léxico: '+contribution_word]+contribution_grams
contribution_ids=feature_ids(contribution_word,word_to_id,bucket=CFG.bucket,min_n=CFG.min_n,max_n=CFG.max_n)
with torch.no_grad():rows=model.input.weight[torch.tensor(contribution_ids)].cpu().numpy()
composed=rows.mean(0);unit=composed/np.linalg.norm(composed)
signed_contributions=(rows@unit)/len(rows)
assert np.isclose(signed_contributions.sum(),np.linalg.norm(composed),rtol=1e-6)
contribution_table=pd.DataFrame({'Característica':contribution_labels,'Fila':contribution_ids,
    'Norma individual':np.linalg.norm(rows,axis=1),'Proyección firmada / L':signed_contributions})
norm_plot=go.Figure(go.Bar(x=contribution_table['Norma individual'].tolist(),y=contribution_labels,orientation='h',
                           marker_color=PALETA['azul']))
style_figure(norm_plot,'Norma de filas consultadas: no es importancia causal',620)
norm_plot.update_yaxes(autorange='reversed');norm_plot.update_xaxes(title_text='Norma L2 del vector de la fila')
for figure in [curve,pca_plot,cosine_plot,norm_plot]:figure.show()
display(contribution_table)

# --- CLASSIFIER ---
classification_texts=['perro muerde gato','gato muerde perro']
classification_tokens=[text.split() for text in classification_texts]
def document_features(tokens,word_ngrams=1):
    features=[('w',word) for word in tokens]
    for size in range(2,word_ngrams+1):
        features.extend(('ng',)+tuple(tokens[start:start+size]) for start in range(len(tokens)-size+1))
    return features

assert Counter(document_features(classification_tokens[0],1))==Counter(document_features(classification_tokens[1],1))
assert Counter(document_features(classification_tokens[0],2))!=Counter(document_features(classification_tokens[1],2))
classifier_features=[document_features(tokens,2) for tokens in classification_tokens]
feature_lexicon=sorted(set(feature for doc in classifier_features for feature in doc))
classifier_ids={feature:i for i,feature in enumerate(feature_lexicon)}
classifier_bags=[[classifier_ids[feature] for feature in doc] for doc in classifier_features]
class_flat,class_offsets=pack_feature_lists(classifier_bags)
bow_flat,bow_offsets=pack_feature_lists([[classifier_ids[feature] for feature in document_features(tokens,1)] for tokens in classification_tokens])
class BagClassifier(nn.Module):
    def __init__(self,nfeatures,dimension,nclasses):
        super().__init__();self.input=nn.EmbeddingBag(nfeatures,dimension,mode='mean',include_last_offset=True)
        self.output=nn.Linear(dimension,nclasses,bias=False)
    def forward(self,flat,offsets):return self.output(self.input(flat,offsets))

torch.manual_seed(4)
classifier=BagClassifier(len(feature_lexicon),8,2)
with torch.no_grad():assert torch.allclose(classifier(bow_flat,bow_offsets)[0],classifier(bow_flat,bow_offsets)[1])
class_targets=torch.tensor([0,1]);class_optimizer=torch.optim.Adam(classifier.parameters(),lr=.05)
with torch.no_grad():class_initial=float(F.cross_entropy(classifier(class_flat,class_offsets),class_targets))
for _ in range(100):
    class_optimizer.zero_grad(set_to_none=True)
    class_loss=F.cross_entropy(classifier(class_flat,class_offsets),class_targets)
    class_loss.backward();class_optimizer.step()
with torch.no_grad():
    class_logits=classifier(class_flat,class_offsets)
    class_final=float(F.cross_entropy(class_logits,class_targets))
    class_predictions=class_logits.argmax(1)
assert class_final<class_initial and torch.equal(class_predictions,class_targets)
CLASSIFIER_REPORT={'initial_loss':class_initial,'final_loss':class_final,'examples':2,'training_accuracy':float((class_predictions==class_targets).float().mean())}
display(pd.DataFrame({'Texto':classification_texts,'Etiqueta de entrenamiento':class_targets.tolist(),
                      'Predicción':class_predictions.tolist(),'P(clase 1)':class_logits.softmax(1)[:,1].tolist()}))
print('Demostración de ajuste de dos textos, sin evaluación de generalización:',CLASSIFIER_REPORT)

# --- NATIVE ---
NATIVE_REPORT={'executed':False}
try:
    import fasttext
except ImportError:
    print('Contraste opcional omitido: requiere el módulo fasttext; el laboratorio principal ya está completo.')
else:
    native_dir=Path('datos_fasttext');native_dir.mkdir(exist_ok=True)
    native_corpus=native_dir/'corpus_contraste.txt'
    native_corpus.write_text('\n'.join(corpus)+'\n',encoding='utf-8')
    native=fasttext.train_unsupervised(str(native_corpus),model='skipgram',dim=8,minCount=1,
        minn=CFG.min_n,maxn=CFG.max_n,bucket=257,epoch=2,thread=1,t=1.,verbose=0)
    native_vocab=native.get_words();native_word_ids={w:native.get_word_id(w) for w in native_vocab}
    comparisons=[]
    for word in ['gato','niño','gatunos','a','</s>']:
        substrings,native_ids=native.get_subwords(word)
        python_ids=feature_ids(word,native_word_ids,bucket=257,min_n=CFG.min_n,max_n=CFG.max_n)
        expected_strings=([word] if word in native_word_ids else [])+character_ngrams(word,CFG.min_n,CFG.max_n)
        assert list(native_ids)==python_ids and list(substrings)==expected_strings
        reconstructed=np.mean([native.get_input_vector(int(i)) for i in native_ids],axis=0) if len(native_ids) else np.zeros(8)
        actual=native.get_word_vector(word)
        assert np.allclose(reconstructed,actual,rtol=1e-5,atol=1e-6)
        comparisons.append({'Palabra':word,'IDs coinciden':True,'N filas':len(native_ids),
                            'Error máximo reconstrucción':float(np.max(np.abs(reconstructed-actual)))})
    native_versions={}
    for package in ['fasttext','fasttext-wheel']:
        try:native_versions[package]=metadata.version(package)
        except metadata.PackageNotFoundError:pass
    NATIVE_REPORT={'executed':True,'comparisons':comparisons,'distributions':native_versions}
    display(pd.DataFrame(comparisons))
    print('Se contrastan extracción, IDs y promedio de consulta; no equivalencia de entrenamientos.')

# --- CHECKS ---
# El vector consultado debe usar la misma media que la capa de entrenamiento.
for word in ['gato','juegan']:
    ids=feature_ids(word,word_to_id,bucket=CFG.bucket,min_n=CFG.min_n,max_n=CFG.max_n)
    with torch.no_grad():expected=model.input.weight[torch.tensor(ids)].mean(0).numpy()
    assert np.allclose(get_vector(word,model),expected)
# La dimensión y la condición OOV no dependen de una proyección PCA.
assert analysis_vectors.shape==(len(analysis_words),CFG.dimension)
assert len(training_history)==CFG.epochs+1 and training_history['Época'].iloc[0]==0
assert CFG.negatives>=1 and len(pairs)>CFG.batch_size
print('Comprobaciones aprobadas: extracción, hashing, lotes, SGNS, gradientes, OOV y clasificación didáctica.')