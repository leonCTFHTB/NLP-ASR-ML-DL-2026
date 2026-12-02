"""Vistas estáticas exactas a partir de datos guardados del laboratorio."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PALETTE={'fondo':'#10131c','panel':'#1c2233','texto':'#e8e7ee','titulo':'#A79Fe3',
         'azul':'#91b9e3','durazno':'#d6a487','dorado':'#d9c58f'}

def render(directory):
    directory=Path(directory)
    with np.load(directory/'datos_laboratorio.npz',allow_pickle=False) as data:
        X=data['X'];history=data['history'];losses=data['losses']
        words=data['vocabulary'].tolist();selected=data['selected_words'].tolist()
        weight_x=data['weight_x'];weight_y=data['weight_y']
    target=directory/'graficos';target.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.facecolor':PALETTE['fondo'],'axes.facecolor':PALETTE['panel'],
        'text.color':PALETTE['texto'],'axes.labelcolor':PALETTE['texto'],
        'xtick.color':PALETTE['texto'],'ytick.color':PALETTE['texto'],
        'axes.edgecolor':'#69708a','font.family':'DejaVu Sans','font.size':11})
    color_map=LinearSegmentedColormap.from_list('clase',[PALETTE['panel'],PALETTE['azul'],PALETTE['dorado']])
    fig,ax=plt.subplots(figsize=(12,10))
    image=ax.imshow(X,cmap=color_map,interpolation='nearest')
    ax.set_xticks(range(len(words)),words,rotation=60,ha='right',fontsize=9)
    ax.set_yticks(range(len(words)),words,fontsize=9)
    ax.set_xlabel('Contexto j');ax.set_ylabel('Centro i')
    ax.set_title('Coocurrencias observadas · corpus didáctico · radio 2',color=PALETTE['titulo'],pad=18)
    fig.colorbar(image,ax=ax,label='Coocurrencia ponderada x_ij',shrink=.8)
    fig.tight_layout();fig.savefig(target/'Mapa_Coocurrencias.png',dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(weight_x,weight_y,color=PALETTE['azul'],lw=2.5)
    first_saturated=np.flatnonzero(weight_y>=1)[0]
    x_max=weight_x[first_saturated]
    ax.axvline(x_max,color=PALETTE['durazno'],ls='--',label=f'x_max={x_max:g}')
    ax.set(xlabel='Coocurrencia ponderada x',ylabel='Peso h(x)',ylim=(0,1.08))
    ax.set_title('Función de ponderación · alpha=0,75',color=PALETTE['titulo'],pad=15)
    ax.grid(color='#34394d',alpha=.7)
    ax.legend(facecolor=PALETTE['panel'],labelcolor=PALETTE['texto'])
    fig.tight_layout();fig.savefig(target/'Funcion_Peso.png',dpi=160);plt.close(fig)

    ids=[words.index(word) for word in selected]
    points=history[0,ids,:];bound=float(np.abs(history[:,ids,:]).max())+.5
    fig,(ax,left_loss)=plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.7,1]})
    for word,(x,y) in zip(selected,points):
        ax.plot([0,x],[0,y],color=PALETTE['azul'],lw=1)
        ax.scatter(x,y,color=PALETTE['durazno'],s=40)
    for side in (-1,1):
        group=sorted([i for i,(x,y) in enumerate(points) if (x<0)==(side<0)],key=lambda i:points[i,1])
        for index,label_y in zip(group,np.linspace(-.85,.85,len(group))):
            ax.annotate(selected[index],points[index],xytext=(side*1.15,label_y),
                        ha='right' if side<0 else 'left',va='center',fontsize=10,
                        bbox={'facecolor':PALETTE['panel'],'edgecolor':'none','pad':2},
                        arrowprops={'arrowstyle':'-','color':PALETTE['azul'],'lw':.7})
    ax.set(xlim=(-bound,bound),ylim=(-bound,bound),xlabel='Componente 0',ylabel='Componente 1')
    ax.set_aspect('equal',adjustable='box');ax.grid(color='#34394d')
    ax.set_title('Suma centro + contexto · época 0',color=PALETTE['titulo'])
    left_loss.scatter([0],[losses[0]],color=PALETTE['dorado'],s=40)
    left_loss.set(xlim=(0,len(losses)-1),ylim=(0,float(losses.max())*1.08),xlabel='Época',ylabel='J suma')
    left_loss.set_title('Pérdida del estado inicial',color=PALETTE['titulo'])
    left_loss.grid(color='#34394d')
    fig.suptitle('Vista estática inicial · la animación contiene los estados posteriores',color=PALETTE['titulo'],fontsize=14)
    fig.tight_layout();fig.savefig(target/'Estado_Inicial_GloVe.png',dpi=160);plt.close(fig)

if __name__=='__main__':render(Path(__file__).resolve().parent)
