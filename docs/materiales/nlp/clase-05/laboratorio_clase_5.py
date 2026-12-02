# Código en orden para IPython/Jupyter.

# --- SETUP ---
from pathlib import Path
from dataclasses import dataclass
from copy import deepcopy
import importlib.metadata as metadata
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset,DataLoader,Subset
from IPython.display import display
import plotly.graph_objects as go
from plotly.subplots import make_subplots

@dataclass(frozen=True)
class Config:
    seed:int=42
    batch_size:int=32
    epochs:int=10
    learning_rate:float=0.01
    momentum:float=0.9
    n_train:int=240
    n_val:int=60
    n_test:int=60
    input_shape:tuple=(3,32,32)
CFG=Config()
torch.manual_seed(CFG.seed);np.random.seed(CFG.seed);torch.set_num_threads(2)
DEVICE=torch.device('cpu')
PALETTE={'bg':'#10131c','panel':'#1c2233','text':'#e8e7ee','violet':'#A79Fe3',
         'blue':'#91b9e3','peach':'#d6a487','gold':'#d9c58f'}
def style(fig,title,height=520):
    fig.update_layout(title=title,height=height,paper_bgcolor=PALETTE['bg'],plot_bgcolor=PALETTE['panel'],
        font={'color':PALETTE['text']},margin={'l':60,'r':40,'t':90,'b':70})
    fig.update_xaxes(gridcolor='#34394d');fig.update_yaxes(gridcolor='#34394d')
    return fig
VERSIONS={p:metadata.version(p) for p in ['torch','numpy','pandas','plotly']}
display(pd.Series(VERSIONS,name='Versión observada').to_frame())
print('CPU; el experimento principal utiliza figuras sintéticas, no CIFAR-10.')

# --- AXES ---
hwc=torch.arange(4*5*3,dtype=torch.float32).reshape(4,5,3)
bchw=hwc.permute(2,0,1).unsqueeze(0)
assert bchw.shape==(1,3,4,5) and torch.equal(bchw[0,:,2,3],hwc[2,3,:])
assert not torch.equal(hwc.reshape(3,4,5),bchw[0])
channels_last=bchw.contiguous(memory_format=torch.channels_last)
assert channels_last.shape==bchw.shape and torch.equal(channels_last,bchw)
display(pd.DataFrame([['HWC',tuple(hwc.shape),hwc.numel()],['NCHW',tuple(bchw.shape),bchw.numel()],
 ['NCHW con memoria channels_last',tuple(channels_last.shape),channels_last.numel()]],
 columns=['Representación','Forma lógica','Elementos']))
print('Píxel seleccionado:',bchw[0,:,2,3].tolist())

# --- CORRELATION ---
def conv_size(length,kernel,stride=1,padding=0,dilation=1):
    if min(length,kernel,stride,dilation)<1 or padding<0:raise ValueError('Geometría inválida')
    result=(length+2*padding-dilation*(kernel-1)-1)//stride+1
    if result<1:raise ValueError('El kernel efectivo no cabe con ese padding')
    return result

def manual_correlation(x,w,bias,stride=1,padding=0,dilation=1):
    """Oráculo NumPy para ejemplos pequeños NCHW, groups=1; sin autograd."""
    x=np.asarray(x);w=np.asarray(w);batch,channels,h,width=x.shape
    outputs,wchannels,kh,kw=w.shape
    if channels!=wchannels:raise ValueError('Canales incompatibles')
    oh=conv_size(h,kh,stride,padding,dilation);ow=conv_size(width,kw,stride,padding,dilation)
    padded=np.pad(x,((0,0),(0,0),(padding,padding),(padding,padding)))
    out=np.empty((batch,outputs,oh,ow),dtype=np.float64)
    for n in range(batch):
        for o in range(outputs):
            for y in range(oh):
                for z in range(ow):
                    patch=padded[n,:,y*stride:y*stride+dilation*(kh-1)+1:dilation,
                                   z*stride:z*stride+dilation*(kw-1)+1:dilation]
                    out[n,o,y,z]=np.sum(patch*w[o])+bias[o]
    return out

numeric_x=torch.arange(1,17,dtype=torch.float64).reshape(1,1,4,4)
numeric_w=torch.tensor([[[[1.,0.],[-1.,2.]]]],dtype=torch.float64)
numeric_b=torch.tensor([.5],dtype=torch.float64)
numeric_y=F.conv2d(numeric_x,numeric_w,numeric_b)
np.testing.assert_allclose(numeric_y.numpy(),manual_correlation(numeric_x,numeric_w,numeric_b))
flipped_y=F.conv2d(numeric_x,numeric_w.flip(-1,-2),numeric_b)
assert numeric_y[0,0,0,0]==8.5 and flipped_y[0,0,0,0]==6.5
display(pd.DataFrame(numeric_y[0,0].numpy()))
print('Primera respuesta: 1×1 + 2×0 + 5×(−1) + 6×2 + 0,5 = 8,5')

# --- CHANNELS ---
rgb_x=torch.cat([numeric_x,2*numeric_x,-numeric_x],dim=1)
k=numeric_w[0,0]
rgb_w=torch.stack([torch.stack([k,0*k,0*k]),torch.stack([.5*k,k,-.25*k])])
rgb_b=torch.tensor([.5,-1.],dtype=torch.float64)
rgb_y=F.conv2d(rgb_x,rgb_w,rgb_b)
np.testing.assert_allclose(rgb_y.numpy(),manual_correlation(rgb_x,rgb_w,rgb_b))
assert rgb_y.shape==(1,2,3,3)
assert torch.allclose(rgb_y[0,:,0,0],torch.tensor([8.5,21.],dtype=torch.float64))
parameter_cases=[]
for cin,cout,kernel,groups in [(3,1,3,1),(3,2,3,1),(3,32,5,1),(32,64,3,1),(4,4,3,2),(4,4,3,4)]:
    layer=nn.Conv2d(cin,cout,kernel,groups=groups,bias=True)
    expected=cout*((cin//groups)*kernel**2+1)
    assert sum(p.numel() for p in layer.parameters())==expected
    parameter_cases.append([cin,cout,kernel,groups,tuple(layer.weight.shape),expected])
parameter_table=pd.DataFrame(parameter_cases,columns=['C entrada','C salida','Kernel','Grupos','Forma de pesos','Parámetros con bias'])
display(parameter_table)
group_input=torch.tensor([1.,2.,10.,20.]).reshape(1,4,1,1).expand(1,4,3,3)
group_layer=nn.Conv2d(4,4,3,groups=2,bias=False)
with torch.no_grad():group_layer.weight.fill_(1)
assert torch.equal(group_layer(group_input).flatten(),torch.tensor([27.,27.,270.,270.]))
print('Linear 3072→32:',3072*32+32,'; Conv2d 3→32, k=3:',3*3*3*32+32)
print('Salidas de distinta estructura; la cuenta no compara precisión.')

# --- SHAPES ---
shape_cases=[(5,3,0,1,1),(5,3,0,2,1),(5,3,2,2,1),(6,3,0,2,1),(64,3,0,1,1),(5,3,0,1,2),(32,5,0,1,1)]
shape_rows=[]
for length,kernel,padding,stride,dilation in shape_cases:
    expected=conv_size(length,kernel,stride,padding,dilation)
    result=F.conv2d(torch.ones(1,1,length,length),torch.ones(1,1,kernel,kernel),padding=padding,stride=stride,dilation=dilation)
    assert result.shape[-2:]==(expected,expected)
    shape_rows.append([length,kernel,padding,stride,dilation,expected])
shape_table=pd.DataFrame(shape_rows,columns=['Entrada','Kernel','Padding por lado','Stride','Dilatación','Salida por eje'])
display(shape_table)
even_input=torch.arange(16,dtype=torch.float64).reshape(1,1,4,4)
even_output=F.conv2d(F.pad(even_input,(0,1,0,1)),torch.ones(1,1,2,2,dtype=torch.float64))
assert even_output.shape==(1,1,4,4)
print('k=2, stride=1: padding asimétrico (izq,der,arriba,abajo)=(0,1,0,1).')

# --- GRADIENTS ---
gradient_x=torch.arange(1,10,dtype=torch.float64).reshape(1,1,3,3).requires_grad_()
gradient_w=torch.ones(1,1,2,2,dtype=torch.float64,requires_grad=True)
gradient_b=torch.zeros(1,dtype=torch.float64,requires_grad=True)
F.conv2d(gradient_x,gradient_w,gradient_b).sum().backward()
expected_dw=torch.tensor([[[[12.,16.],[24.,28.]]]],dtype=torch.float64)
expected_dx=torch.tensor([[[[1.,2.,1.],[2.,4.,2.],[1.,2.,1.]]]],dtype=torch.float64)
assert torch.equal(gradient_w.grad,expected_dw) and torch.equal(gradient_x.grad,expected_dx)
assert gradient_b.grad.item()==4
with torch.no_grad():
    delta=1e-6;plus=gradient_w.clone();minus=gradient_w.clone()
    plus[0,0,0,0]+=delta;minus[0,0,0,0]-=delta
    finite=(F.conv2d(gradient_x,plus,gradient_b).sum()-F.conv2d(gradient_x,minus,gradient_b).sum())/(2*delta)
assert np.isclose(finite.item(),12.,atol=1e-7)
display(pd.DataFrame(gradient_w.grad[0,0].numpy()));display(pd.DataFrame(gradient_x.grad[0,0].numpy()))
GRADIENT_REPORT={'weight_gradient':gradient_w.grad[0,0].tolist(),'input_gradient':gradient_x.grad[0,0].tolist(),
                 'bias_gradient':gradient_b.grad.item(),'finite_difference':finite.item()}

# --- RECEPTIVE ---
rf_ops=[('Conv 1',3,1,1),('Conv 2',3,1,1),('Pool 1',2,2,1),('Conv 3',3,1,1),('Conv 4',3,1,1),
        ('Pool 2',2,2,1),('Conv 5',3,1,1),('Conv 6',3,1,1),('Pool 3',2,2,1)]
receptive,jump=1,1;rf_rows=[]
for name,kernel,stride,dilation in rf_ops:
    receptive+=(kernel-1)*dilation*jump;jump*=stride
    rf_rows.append([name,kernel,stride,receptive,jump])
rf_table=pd.DataFrame(rf_rows,columns=['Etapa','Kernel','Stride local','Campo teórico por eje','Salto sobre entrada'])
assert (receptive,jump)==(36,8)
display(rf_table)
print('El alcance puede incluir padding; no son píxeles reales adicionales.')

# --- RELU ---
relu_input=torch.tensor([-2.,0.,1.,2.24],dtype=torch.float64,requires_grad=True)
relu_output=F.relu(relu_input);relu_output.sum().backward()
assert torch.equal(relu_input.grad,torch.tensor([0.,0.,1.,1.],dtype=torch.float64))
assert relu_output.shape==relu_input.shape
display(pd.DataFrame({'Entrada':relu_input.detach().numpy(),'ReLU':relu_output.detach().numpy(),
                      'Derivada elegida por PyTorch':relu_input.grad.numpy()}))

# --- POOLING ---
pool_input=torch.tensor([[[[1.,9.,2.,3.],[3.,4.,8.,1.],[7.,0.,5.,6.],[2.,1.,4.,0.]]]],requires_grad=True)
max_values,max_indices=F.max_pool2d(pool_input,2,2,return_indices=True)
average_values=F.avg_pool2d(pool_input,2,2)
assert torch.equal(max_values.detach(),torch.tensor([[[[9.,8.],[7.,6.]]]]))
assert torch.equal(average_values.detach(),torch.tensor([[[[4.25,3.5],[2.5,3.75]]]]))
max_values.sum().backward()
assert pool_input.grad.count_nonzero()==4 and pool_input.grad.sum()==4
negative_input=-torch.arange(4,0,-1,dtype=torch.float32).reshape(1,1,2,2)
assert F.max_pool2d(negative_input,2,1,padding=1)[0,0,0,0]==-4
assert F.avg_pool2d(negative_input,2,1,1,count_include_pad=True)[0,0,0,0]==-1
assert F.avg_pool2d(negative_input,2,1,1,count_include_pad=False)[0,0,0,0]==-4
region_a=torch.tensor([[[[1.,9.],[3.,4.]]]]);region_b=torch.tensor([[[[8.,9.],[0.,2.]]]])
assert not torch.equal(region_a,region_b) and torch.equal(F.max_pool2d(region_a,2),F.max_pool2d(region_b,2))
signal=torch.tensor([[[[0.,1.,0.,0.]]]]);shifted=torch.tensor([[[[0.,0.,1.,0.]]]])
assert not torch.equal(F.max_pool2d(signal,(1,2)),F.max_pool2d(shifted,(1,2)))
display(pd.DataFrame(max_values.detach()[0,0].numpy()));display(pd.DataFrame(average_values.detach()[0,0].numpy()))
print('Sin parámetros entrenables; gradientes por los máximos seleccionados.')

# --- HEAD ---
assert nn.Flatten(start_dim=1)(torch.arange(2*2*5*5).reshape(2,2,5,5)).shape==(2,50)
head_logits=torch.tensor([[2.,1.,-1.]],dtype=torch.float64,requires_grad=True)
head_target=torch.tensor([0],dtype=torch.long)
ce=F.cross_entropy(head_logits,head_target)
assert torch.allclose(ce,torch.logsumexp(head_logits,dim=1)[0]-head_logits[0,0])
head_probs=head_logits.softmax(dim=1)
assert torch.allclose(head_probs.sum(1),torch.ones(1,dtype=torch.float64))
assert head_probs.argmax(1).item()==head_logits.argmax(1).item()
wrong_ce=F.cross_entropy(head_probs,head_target)
assert not torch.allclose(ce,wrong_ce)
display(pd.DataFrame({'Logit':head_logits.detach()[0].numpy(),'Softmax para consulta':head_probs.detach()[0].numpy()}))
HEAD_REPORT={'ce_logits':ce.item(),'ce_softmax_incorrecto':wrong_ce.item()}
print('CE(logits):',ce.item(),'; CE(softmax(logits)) calcula otra función:',wrong_ce.item())

# --- VGG ---
vgg_counts=[2,2,3,3,3];vgg_widths=[64,128,256,512,512]
vgg_rows=[];cin=3;side=224;vgg_conv_parameters=0
for block,(repeats,cout) in enumerate(zip(vgg_counts,vgg_widths),1):
    block_parameters=0
    for _ in range(repeats):block_parameters+=cout*(cin*3*3+1);cin=cout
    vgg_conv_parameters+=block_parameters;side//=2
    vgg_rows.append([block,repeats,cout,side,block_parameters])
vgg_table=pd.DataFrame(vgg_rows,columns=['Bloque','Convoluciones','Canales','Lado después de pool','Parámetros Conv'])
vgg_fc_parameters=sum((a+1)*b for a,b in [(512*7*7,4096),(4096,4096),(4096,1000)])
assert sum(vgg_counts)+3==16 and side==7 and vgg_conv_parameters+vgg_fc_parameters==138357544
display(vgg_table)
print('VGG-16 de 1000 clases:',vgg_conv_parameters+vgg_fc_parameters,'parámetros, sin reservar sus matrices.')

# --- BATCHNORM ---
bn_x=torch.tensor([[[[1.,2.]],[[10.,12.]]],[[[3.,4.]],[[14.,16.]]]],dtype=torch.float64)
bn=nn.BatchNorm2d(2,eps=1e-5,momentum=.1).double()
with torch.no_grad():bn.weight.copy_(torch.tensor([2.,.5]));bn.bias.copy_(torch.tensor([1.,-1.]))
bn.train();bn_y=bn(bn_x)
axes=(0,2,3);bn_mean=bn_x.mean(axes);bn_var=bn_x.var(axes,correction=0);bn_var_unbiased=bn_x.var(axes,correction=1)
bn_manual=(bn_x-bn_mean[None,:,None,None])/torch.sqrt(bn_var[None,:,None,None]+bn.eps)
bn_manual=bn_manual*bn.weight[None,:,None,None]+bn.bias[None,:,None,None]
assert torch.allclose(bn_y,bn_manual,atol=1e-12)
assert torch.allclose(bn.running_mean,.1*bn_mean)
assert torch.allclose(bn.running_var,.9*torch.ones(2,dtype=torch.float64)+.1*bn_var_unbiased)
bn.eval()
with torch.no_grad():
    bn_eval=bn(bn_x)
    expected=(bn_x-bn.running_mean[None,:,None,None])/torch.sqrt(bn.running_var[None,:,None,None]+bn.eps)
    expected=expected*bn.weight[None,:,None,None]+bn.bias[None,:,None,None]
    assert torch.allclose(bn_eval,expected,atol=1e-12)
    assert torch.allclose(bn_eval,torch.cat([bn(bn_x[:1]),bn(bn_x[1:])]),atol=1e-12)
    bn_probe=deepcopy(bn).train();before=bn_probe.num_batches_tracked.item();bn_probe(bn_x)
    assert bn_probe.num_batches_tracked.item()==before+1
bn_no_running=nn.BatchNorm2d(2,affine=False,track_running_stats=False).double().eval()
assert not torch.allclose(bn_no_running(bn_x)[0],bn_no_running(bn_x[:1])[0])
assert nn.BatchNorm2d(1)(torch.ones(1,1,1,2)).shape==(1,1,1,2)
try:nn.BatchNorm2d(1)(torch.ones(1,1,1,1))
except ValueError:pass
else:raise AssertionError('Se esperaba el rechazo de un único valor por canal en train')
bn_table=pd.DataFrame({'Canal':[0,1],'Media batch':bn_mean.numpy(),'Varianza forward':bn_var.numpy(),
 'Varianza insesgada para buffer':bn_var_unbiased.numpy(),'running_mean':bn.running_mean.numpy(),'running_var':bn.running_var.numpy()})
display(bn_table)
BN_REPORT={'stats':bn_table.to_dict('records'),'max_forward_error':float((bn_y-bn_manual).abs().max().detach()),
 'train_eval_differ':not torch.allclose(bn_y,bn_eval)}

# --- MODEL ---
class CompactCNN(nn.Module):
    """Seis Conv y dos Linear inspiradas en VGG; devuelve logits (N, clases)."""
    def __init__(self,input_shape=(3,32,32),num_classes=10,use_batchnorm=False):
        super().__init__()
        if len(input_shape)!=3 or input_shape[0]<1 or min(input_shape[1:])<8 or num_classes<2:
            raise ValueError('Se requiere CHW con C>=1, H,W>=8 y al menos dos clases')
        self.input_shape=tuple(input_shape)
        def block(cin,cout):
            layers=[]
            for a,b in [(cin,cout),(cout,cout)]:
                layers.append(nn.Conv2d(a,b,3,padding=1,bias=not use_batchnorm))
                if use_batchnorm:layers.append(nn.BatchNorm2d(b))
                layers.append(nn.ReLU())
            return nn.Sequential(*layers,nn.MaxPool2d(2,2))
        self.block1=block(input_shape[0],32);self.block2=block(32,64);self.block3=block(64,64)
        self.flatten=nn.Flatten(start_dim=1)
        self.fc1=nn.Linear(64*(input_shape[1]//8)*(input_shape[2]//8),512)
        self.activation=nn.ReLU();self.fc2=nn.Linear(512,num_classes)
        for module in self.modules():
            if isinstance(module,nn.Conv2d) or module is self.fc1:
                nn.init.kaiming_normal_(module.weight,mode='fan_in',nonlinearity='relu')
                if module.bias is not None:nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.fc2.weight);nn.init.zeros_(self.fc2.bias)
    def forward(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=self.input_shape:
            raise ValueError(f'Entrada esperada: (N,{self.input_shape}); recibida: {tuple(x.shape)}')
        x=self.block1(x);x=self.block2(x);x=self.block3(x)
        return self.fc2(self.activation(self.fc1(self.flatten(x))))

def trace_shapes(model,x):
    records=[];handles=[];was_training=model.training
    for name,module in model.named_modules():
        if not list(module.children()):
            def record(layer,inputs,output,name=name):
                records.append({'Capa':name,'Operación':type(layer).__name__,'Entrada':tuple(inputs[0].shape),
                 'Salida':tuple(output.shape),'Parámetros':sum(p.numel() for p in layer.parameters(recurse=False))})
            handles.append(module.register_forward_hook(record))
    try:
        model.eval()
        with torch.no_grad():model(x)
    finally:
        for handle in handles:handle.remove()
        model.train(was_training)
    return pd.DataFrame(records)

shape_model=CompactCNN(num_classes=10)
model_shape_table=trace_shapes(shape_model,torch.zeros(2,3,32,32))
assert shape_model(torch.zeros(1,3,32,32)).shape==(1,10) and shape_model.fc1.in_features==1024
assert sum(p.numel() for p in shape_model.parameters())==669354
assert sum(isinstance(m,nn.Conv2d) for m in shape_model.modules())==6
assert not any(isinstance(m,nn.Softmax) for m in shape_model.modules())
rectangle_model=CompactCNN((1,40,32),3)
assert rectangle_model.fc1.in_features==1280 and rectangle_model(torch.zeros(1,1,40,32)).shape==(1,3)
try:shape_model(torch.zeros(1,3,28,28))
except ValueError:pass
else:raise AssertionError('La entrada debe respetar la forma declarada')
bn_variant=CompactCNN(num_classes=10,use_batchnorm=True).eval()
with torch.no_grad():assert bn_variant(torch.zeros(1,3,32,32)).shape==(1,10)
display(model_shape_table)
print('Modelo de diez clases:',sum(p.numel() for p in shape_model.parameters()),'parámetros.')

# --- DATA ---
CLASS_NAMES=['barra vertical','barra horizontal','anillo']
def make_shapes_dataset(n,seed):
    if n%3:raise ValueError('La demostración debe ser balanceada entre tres clases')
    rng=torch.Generator().manual_seed(seed)
    yy,xx=torch.meshgrid(torch.arange(32),torch.arange(32),indexing='ij')
    labels=torch.arange(n)%3;images=[]
    for label in labels:
        cx=int(torch.randint(10,22,(1,),generator=rng));cy=int(torch.randint(10,22,(1,),generator=rng))
        half=int(torch.randint(2,4,(1,),generator=rng));radius=int(torch.randint(6,10,(1,),generator=rng))
        if label==0:mask=(xx-cx).abs()<=half
        elif label==1:mask=(yy-cy).abs()<=half
        else:mask=(torch.sqrt((xx-cx).float()**2+(yy-cy).float()**2)-radius).abs()<=half/2
        color=.5+.4*torch.rand(3,1,1,generator=rng)
        image=.08+.8*mask.float()[None]*color+.05*torch.randn(3,32,32,generator=rng)
        images.append(image.clamp(0,1))
    return torch.stack(images),labels.long()
raw_train,y_train=make_shapes_dataset(CFG.n_train,CFG.seed+10)
raw_val,y_val=make_shapes_dataset(CFG.n_val,CFG.seed+20)
raw_test,y_test=make_shapes_dataset(CFG.n_test,CFG.seed+30)
train_mean=raw_train.mean((0,2,3),keepdim=True)
train_std=raw_train.std((0,2,3),correction=0,keepdim=True).clamp_min(1e-6)
def normalize_images(x):return (x-train_mean)/train_std
train_data=TensorDataset(normalize_images(raw_train),y_train)
val_data=TensorDataset(normalize_images(raw_val),y_val);test_data=TensorDataset(normalize_images(raw_test),y_test)
def loader(data,shuffle=False,seed=CFG.seed):
    return DataLoader(data,batch_size=CFG.batch_size,shuffle=shuffle,num_workers=0,
                      generator=torch.Generator().manual_seed(seed))
train_loader=loader(train_data,True);train_eval_loader=loader(train_data)
val_loader=loader(val_data);test_loader=loader(test_data)
assert y_train.dtype==torch.long and len(y_train)%CFG.batch_size!=0
assert raw_train.min()>=0 and raw_train.max()<=1
assert torch.allclose(train_data.tensors[0].mean((0,2,3)),torch.zeros(3),atol=1e-6)
DATA_REPORT={'mode':'synthetic_shapes','train':len(train_data),'validation':len(val_data),'test':len(test_data),
 'classes':CLASS_NAMES,'normalization_mean':train_mean.flatten().tolist(),'normalization_std':train_std.flatten().tolist(),
 'last_train_batch':len(y_train)%CFG.batch_size,'seeds':{'train':CFG.seed+10,'validation':CFG.seed+20,'test':CFG.seed+30}}
display(pd.DataFrame({'Partición':['train','validación','prueba'],'Ejemplos':[len(train_data),len(val_data),len(test_data)],
 'Uso':['Actualizar pesos','Elegir checkpoint','Evaluar una vez']}))
examples_figure=make_subplots(rows=1,cols=3,subplot_titles=CLASS_NAMES)
for i in range(3):
    examples_figure.add_trace(go.Image(z=(raw_train[i].permute(1,2,0)*255).round().byte().numpy().tolist()),1,i+1)
    examples_figure.update_xaxes(visible=False,row=1,col=i+1);examples_figure.update_yaxes(visible=False,row=1,col=i+1)
style(examples_figure,'Ejemplos sintéticos de entrenamiento · antes de normalizar',430);examples_figure.show()

# --- TRAIN ---
def evaluate(model,data_loader,device=DEVICE):
    was_training=model.training;model.eval();loss_sum=0.;correct=0;count=0
    try:
        with torch.no_grad():
            for images,labels in data_loader:
                images,labels=images.to(device),labels.to(device);logits=model(images)
                loss_sum+=F.cross_entropy(logits,labels,reduction='sum').item()
                correct+=(logits.argmax(1)==labels).sum().item();count+=len(labels)
    finally:model.train(was_training)
    if count==0:raise ValueError('No hay ejemplos para evaluar')
    return {'loss':loss_sum/count,'accuracy':correct/count,'examples':count}

def fit(model,train_loader,train_eval_loader,val_loader,epochs,learning_rate,momentum,device=DEVICE):
    model.to(device);optimizer=torch.optim.SGD(model.parameters(),lr=learning_rate,momentum=momentum)
    ti=evaluate(model,train_eval_loader,device);vi=evaluate(model,val_loader,device)
    history=[{'epoch':0,'online_train_loss':np.nan,'train_loss':ti['loss'],'train_accuracy':ti['accuracy'],
              'val_loss':vi['loss'],'val_accuracy':vi['accuracy']}]
    best_loss=vi['loss'];best_epoch=0;best_state=deepcopy(model.state_dict())
    for epoch in range(1,epochs+1):
        model.train();online_loss=0.;examples=0
        for images,labels in train_loader:
            images,labels=images.to(device),labels.to(device);optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(images),labels)
            if not torch.isfinite(loss):raise FloatingPointError('Pérdida no finita')
            loss.backward();optimizer.step()
            online_loss+=loss.detach().item()*len(labels);examples+=len(labels)
        tm=evaluate(model,train_eval_loader,device);vm=evaluate(model,val_loader,device)
        history.append({'epoch':epoch,'online_train_loss':online_loss/examples,'train_loss':tm['loss'],
            'train_accuracy':tm['accuracy'],'val_loss':vm['loss'],'val_accuracy':vm['accuracy']})
        if vm['loss']<best_loss:best_loss=vm['loss'];best_epoch=epoch;best_state=deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model,pd.DataFrame(history),best_epoch
torch.manual_seed(CFG.seed)
model=CompactCNN(CFG.input_shape,num_classes=len(CLASS_NAMES))
model,training_history,best_epoch=fit(model,train_loader,train_eval_loader,val_loader,CFG.epochs,CFG.learning_rate,CFG.momentum)
assert np.isfinite(training_history.train_loss).all() and len(training_history)==CFG.epochs+1
assert training_history.train_loss.iloc[-1]<training_history.train_loss.iloc[0]
display(training_history)
print('Checkpoint elegido por pérdida de validación:',best_epoch)

# --- TEST ---
test_metrics=evaluate(model,test_loader)
model.eval()
with torch.no_grad():
    test_logits=model(test_data.tensors[0]);test_predictions=test_logits.argmax(1)
    confusion=torch.bincount(y_test*len(CLASS_NAMES)+test_predictions,minlength=len(CLASS_NAMES)**2).reshape(len(CLASS_NAMES),len(CLASS_NAMES))
    assert confusion.diag().sum().item()/len(y_test)==test_metrics['accuracy']
TRAINING_REPORT={'initial_train_loss':float(training_history.train_loss.iloc[0]),
 'final_train_loss':float(training_history.train_loss.iloc[-1]),'best_epoch':best_epoch,'test':test_metrics,
 'selected_train_loss':float(training_history.loc[training_history.epoch==best_epoch,'train_loss'].iloc[0]),
 'selected_validation_loss':float(training_history.loc[training_history.epoch==best_epoch,'val_loss'].iloc[0]),
 'confusion':confusion.tolist(),'parameters':sum(p.numel() for p in model.parameters()),'dataset':'synthetic_shapes'}
display(pd.Series(test_metrics,name='Prueba sintética; checkpoint por validación').to_frame())
display(pd.DataFrame(confusion.numpy(),index=CLASS_NAMES,columns=CLASS_NAMES))

# --- PLOTS ---
heat_colors=[[0,PALETTE['panel']],[1,PALETTE['blue']]]
conv_figure=make_subplots(rows=1,cols=3,subplot_titles=['Entrada','Pesos sin invertir','Salida calculada'])
for col,array in enumerate([numeric_x[0,0].numpy(),numeric_w[0,0].numpy(),numeric_y[0,0].numpy()],1):
    conv_figure.add_trace(go.Heatmap(z=array.tolist(),text=array.tolist(),texttemplate='%{text}',colorscale=heat_colors,showscale=False),1,col)
    conv_figure.update_yaxes(autorange='reversed',row=1,col=col)
style(conv_figure,'Correlación cruzada exacta · bias = 0,5',420)
pool_figure=make_subplots(rows=1,cols=3,subplot_titles=['Entrada','Máximos','Promedios'])
for col,array in enumerate([pool_input.detach()[0,0].numpy(),max_values.detach()[0,0].numpy(),average_values.detach()[0,0].numpy()],1):
    pool_figure.add_trace(go.Heatmap(z=array.tolist(),text=array.tolist(),texttemplate='%{text}',colorscale=heat_colors,zmin=0,zmax=9,showscale=col==3),1,col)
    pool_figure.update_yaxes(autorange='reversed',row=1,col=col)
style(pool_figure,'Pooling 2×2, stride 2 · escala compartida',420)
history_figure=make_subplots(rows=1,cols=2,subplot_titles=['Pérdida al final de época','Exactitud'])
for split,label,color in [('train','Train',PALETTE['blue']),('val','Validación',PALETTE['gold'])]:
    history_figure.add_trace(go.Scatter(x=training_history.epoch.tolist(),y=training_history[f'{split}_loss'].tolist(),name=label,line={'color':color}),1,1)
    history_figure.add_trace(go.Scatter(x=training_history.epoch.tolist(),y=training_history[f'{split}_accuracy'].tolist(),name=label,showlegend=False,line={'color':color}),1,2)
history_figure.update_xaxes(title_text='Época (0 = inicial)');history_figure.update_yaxes(range=[0,1.05],row=1,col=2)
style(history_figure,'Datos sintéticos · prueba excluida de la selección')
with torch.no_grad():
    inspection_input=val_data.tensors[0][:1];inspected_pre=model.block1[0](inspection_input)
    inspected_post=model.block1[1](inspected_pre)
inspection_figure=make_subplots(rows=2,cols=4,subplot_titles=[f'Conv · canal {i}' for i in range(4)]+[f'ReLU · canal {i}' for i in range(4)])
inspection_limit=float(inspected_pre[:,:4].abs().max())
for row,tensor in enumerate([inspected_pre,inspected_post],1):
    for col in range(1,5):
        inspection_figure.add_trace(go.Heatmap(z=tensor[0,col-1].numpy().tolist(),zmin=-inspection_limit,zmax=inspection_limit,
            colorscale=[[0,PALETTE['blue']],[.5,PALETTE['panel']],[1,PALETTE['peach']]],showscale=row==2 and col==4),row,col)
        inspection_figure.update_yaxes(autorange='reversed',row=row,col=col)
style(inspection_figure,'Validación · cuatro canales · escala compartida',720)
for fig in [conv_figure,pool_figure,history_figure,inspection_figure]:fig.show()

# --- CIFAR ---
def build_cifar_loaders(root='./data',download=False,seed=42,train_limit=4096,val_limit=1000,test_limit=1000):
    """Ruta opcional para CIFAR-10 real, con resultados separados de la demostración."""
    from torchvision import datasets,transforms
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.5,.5,.5),(.5,.5,.5))])
    full_train=datasets.CIFAR10(root=root,train=True,download=download,transform=transform)
    full_test=datasets.CIFAR10(root=root,train=False,download=download,transform=transform)
    order=torch.randperm(len(full_train),generator=torch.Generator().manual_seed(seed)).tolist()
    cut=int(.9*len(full_train));train_ids=order[:cut];val_ids=order[cut:]
    if min(train_limit,val_limit,test_limit)<1:raise ValueError('Los límites deben ser positivos')
    train_ids=train_ids[:min(train_limit,len(train_ids))];val_ids=val_ids[:min(val_limit,len(val_ids))]
    assert set(train_ids).isdisjoint(val_ids)
    train=Subset(full_train,train_ids);val=Subset(full_train,val_ids)
    test=Subset(full_test,list(range(min(test_limit,len(full_test)))))
    return loader(train,True,seed),loader(train),loader(val),loader(test),full_train.classes
RUN_CIFAR=False
CIFAR_REPORT={'executed':False,'reason':'Ruta opcional desactivada; las métricas guardadas son sintéticas.'}
if RUN_CIFAR:
    ct,cte,cv,cs,cifar_classes=build_cifar_loaders(download=True)
    torch.manual_seed(CFG.seed);cifar_model=CompactCNN(num_classes=10)
    cifar_model,cifar_history,cifar_best=fit(cifar_model,ct,cte,cv,CFG.epochs,CFG.learning_rate,CFG.momentum)
    CIFAR_REPORT={'executed':True,'selected_epoch':cifar_best,'test':evaluate(cifar_model,cs),
                  'classes':cifar_classes,'note':'Subconjuntos, no entrenamiento completo de CIFAR-10.'}
    display(cifar_history);print(CIFAR_REPORT)
else:print(CIFAR_REPORT['reason'])

# --- TEXT ---
text_ids=torch.tensor([[1,2,3,4],[4,3,2,1]])
embedding=nn.Embedding(8,6);text_embeddings=embedding(text_ids) # B,L,D
text_channels=text_embeddings.transpose(1,2) # B,D,L
text_conv=nn.Conv1d(6,4,kernel_size=2)
text_maps=F.relu(text_conv(text_channels));text_summary=text_maps.amax(dim=-1)
assert text_embeddings.shape==(2,4,6) and text_maps.shape==(2,4,3) and text_summary.shape==(2,4)
print('BLD:',tuple(text_embeddings.shape),'→ BCL:',tuple(text_maps.shape),'→ resumen:',tuple(text_summary.shape))
print('Comprobación de formas sin entrenamiento textual ni tokens de relleno.')

# --- CHECKS ---
assert len(training_history)==CFG.epochs+1 and training_history.epoch.iloc[0]==0
assert numeric_y.shape==(1,1,3,3)
assert abs(HEAD_REPORT['ce_logits']-HEAD_REPORT['ce_softmax_incorrecto'])>1e-3
assert BN_REPORT['max_forward_error']<1e-12
assert confusion.sum().item()==CFG.n_test and sum(p.numel() for p in model.parameters())==665763
print('Comprobaciones aprobadas: ejes, correlación, canales, geometría, gradientes, pooling, logits, BatchNorm, formas y evaluación.')