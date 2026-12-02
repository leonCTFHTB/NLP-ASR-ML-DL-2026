"""Copias PNG exactas de los datos que se muestran mediante Plotly."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def render(directory):
    directory=Path(directory);out=directory/'graficos';out.mkdir(exist_ok=True)
    d=np.load(directory/'datos_laboratorio.npz')
    bg,panel,text,blue,peach,gold='#10131c','#1c2233','#e8e7ee','#91b9e3','#d6a487','#d9c58f'
    plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':panel,'axes.edgecolor':'#555d75',
        'axes.labelcolor':text,'text.color':text,'xtick.color':text,'ytick.color':text,
        'font.family':'DejaVu Sans','font.size':12,'savefig.facecolor':bg})
    def finish(fig,ax,title,name):
        ax.set_title(title,color='#A79Fe3',fontsize=15,pad=17)
        fig.tight_layout();fig.savefig(out/name,dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6))
    ax.plot(d['epochs'],d['fixed_loss'],color=gold,lw=2.5)
    ax.set(xlabel='Época (0 = inicial)',ylabel='Pérdida media por par')
    ax.grid(alpha=.18);finish(fig,ax,'SGNS con pares y negativos de evaluación fijos (train)','Curva_SGNS.png')

    coords=d['pca_coordinates'];known=d['known'];words=d['words']
    fig,ax=plt.subplots(figsize=(11,7))
    for flag,marker,label,color in [(True,'o','En vocabulario',blue),(False,'D','OOV',peach)]:
        mask=known==flag
        ax.scatter(*coords[mask].T,s=85,c=color,marker=marker,label=label,zorder=3)
    # Desplazamientos de etiquetas: solo afectan la presentación, no las coordenadas.
    for i,(word,xy) in enumerate(zip(words,coords)):
        ax.annotate(str(word),xy,xytext=(9,10 if i%2==0 else -15),textcoords='offset points',fontsize=11,
                    arrowprops={'arrowstyle':'-','color':'#747b94','lw':.6})
    ax.margins(.2);ax.set_aspect('equal',adjustable='datalim')
    ax.set(xlabel='Componente principal 1',ylabel='Componente principal 2');ax.grid(alpha=.18)
    legend=ax.legend(facecolor=panel,edgecolor='#747b94');plt.setp(legend.get_texts(),color=text)
    finish(fig,ax,f'PCA de la selección · varianza en dos componentes: {float(d["pca_explained"]):.1%}','PCA_Palabras.png')

    fig,ax=plt.subplots(figsize=(10,9))
    cmap=LinearSegmentedColormap.from_list('curso',[blue,panel,peach])
    im=ax.imshow(d['cosines'],vmin=-1,vmax=1,cmap=cmap)
    ax.set_xticks(range(len(words)),words,rotation=40,ha='right');ax.set_yticks(range(len(words)),words)
    for row in range(len(words)):
        for col in range(len(words)):
            value=float(d['cosines'][row,col])
            ax.text(col,row,f'{value:.2f}',ha='center',va='center',fontsize=9,color=bg if abs(value)>.65 else text)
    fig.colorbar(im,ax=ax,label='Coseno')
    finish(fig,ax,'Coseno en dimensión 32 · no correlación estadística','Cosenos_Originales.png')

    labels=d['contribution_labels'];fig,ax=plt.subplots(figsize=(11,7))
    ax.barh(range(len(labels)),d['row_norms'],color=blue)
    ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis()
    ax.set_xlabel('Norma L2 del vector de la fila');ax.grid(axis='x',alpha=.18)
    finish(fig,ax,'Norma de filas consultadas · no es importancia causal','Normas_Fragmentos.png')

if __name__=='__main__':
    import sys
    render(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parent)
