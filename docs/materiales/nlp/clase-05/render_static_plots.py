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
    cmap=LinearSegmentedColormap.from_list('course',[panel,blue])
    signed=LinearSegmentedColormap.from_list('signed',[blue,panel,peach])
    def finish(fig,title,name):
        fig.suptitle(title,color='#A79Fe3',fontsize=15)
        fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/name,dpi=150);plt.close(fig)
    for name,title,arrays,labels,limits in [
        ('Correlacion_Cruzada.png','Correlación cruzada exacta',[d['numeric_x'],d['numeric_w'],d['numeric_y']],
         ['Entrada','Pesos sin invertir','Salida, bias = 0,5'],None),
        ('Pooling_Calculado.png','Pooling 2×2, stride 2 · escala compartida',[d['pool_input'],d['max_values'],d['average_values']],
         ['Entrada','Max pooling','Average pooling'],(0,9))]:
        fig,axes=plt.subplots(1,3,figsize=(12,4.5))
        for ax,arr,label in zip(axes,arrays,labels):
            kwargs={} if limits is None else {'vmin':limits[0],'vmax':limits[1]}
            ax.imshow(arr,cmap=cmap,**kwargs);ax.set_title(label,color=peach)
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):ax.text(j,i,f'{float(arr[i,j]):g}',ha='center',va='center',color=text)
            ax.set_xticks(range(arr.shape[1]));ax.set_yticks(range(arr.shape[0]))
        finish(fig,title,name)
    fig,axes=plt.subplots(1,3,figsize=(12,4.5))
    for i,ax in enumerate(axes):
        ax.imshow(d['examples'][i].transpose(1,2,0));ax.set_title(str(d['classes'][i]),color=peach);ax.axis('off')
    finish(fig,'Entrenamiento sintético · antes de normalizar','Ejemplos_Sinteticos.png')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for split,label,color in [('train','Train',blue),('val','Validación',gold)]:
        axes[0].plot(d['epochs'],d[split+'_loss'],label=label,color=color,lw=2)
        axes[1].plot(d['epochs'],d[split+'_accuracy'],label=label,color=color,lw=2)
    for ax in axes:
        ax.axvline(int(d['best_epoch']),color=peach,lw=1,ls='--',label='Checkpoint seleccionado')
        ax.grid(alpha=.2);ax.set_xlabel('Época (0 = inicial)')
        legend=ax.legend(facecolor=panel,edgecolor='#747b94',fontsize=10);plt.setp(legend.get_texts(),color=text)
    axes[0].set_ylabel('CrossEntropy media');axes[1].set_ylabel('Exactitud');axes[1].set_ylim(-.02,1.05)
    finish(fig,'Datos sintéticos · estados al final de época · prueba fuera de la selección','Entrenamiento_Sintetico.png')
    fig,axes=plt.subplots(2,4,figsize=(13,7))
    for row,arr in enumerate([d['pre_maps'],d['post_maps']]):
        for channel in range(4):
            ax=axes[row,channel]
            im=ax.imshow(arr[channel],cmap=signed,vmin=-float(d['inspection_limit']),vmax=float(d['inspection_limit']))
            ax.set_title(f'{"Conv" if row==0 else "ReLU"} · canal {channel}',color=peach);ax.axis('off')
    fig.suptitle('Una imagen de validación · antes y después de ReLU · escala compartida',color='#A79Fe3',fontsize=15)
    fig.subplots_adjust(top=.88,bottom=.08,left=.04,right=.87,wspace=.12,hspace=.2)
    cax=fig.add_axes([.9,.15,.02,.63]);fig.colorbar(im,cax=cax,label='Respuesta')
    fig.savefig(out/'Activaciones_Calculadas.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    import sys
    render(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parent)
