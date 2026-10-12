"""Two-class heads over the unchanged reviewed corporate graph architectures."""
import torch
from torch import nn
from torch.nn import functional as F
from gnn_models import GraphRegressor, message_weights
from graph4mm_risk import Graph4MMRisk
from ktgnn_risk import KTGNNRisk
from thgnn_risk import THGNNRisk


class TransferableClassificationHeads(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.hidden=hidden
        self.source=nn.Linear(hidden,2)
        self.target=nn.Linear(hidden,2)
        count=2*(hidden+1)
        self.transform=nn.Sequential(nn.Linear(count,2*hidden),nn.ReLU(),nn.Linear(2*hidden,count))

    def forward(self,h):
        parameters=torch.cat([self.source.weight.flatten(),self.source.bias])
        generated=self.transform(parameters)
        return self.source(h), self.target(h), F.linear(h,generated[:2*self.hidden].reshape(2,self.hidden),generated[2*self.hidden:])


class Classifier(nn.Module):
    def __init__(self,name,data,settings):
        super().__init__()
        self.name=name
        self.register_buffer('edges',torch.from_numpy(data['graph']['edge_index'].copy()).T.contiguous(),persistent=False)
        self.register_buffer('edge_type',torch.from_numpy(data['graph']['edge_type'].copy()),persistent=False)
        similarities=torch.from_numpy(data['graph']['edge_similarity'].copy())
        self.register_buffer('weights',message_weights(self.edge_type,similarities),persistent=False)
        features=torch.from_numpy(data['features']['Fin+TV'])
        if name in {'gatv2','rgcn'}:
            model=GraphRegressor(name,7258,settings['hidden'],settings['dropout'],settings['gat_heads'])
            model.head=nn.Linear(settings['hidden'],2)
        elif name=='graph4mm_risk':
            model=Graph4MMRisk(features,self.edges,self.weights,hidden=settings['hidden'],heads=settings['heads'],
                dropout=settings['dropout'],alpha=settings['alpha'],steps=settings['diffusion_steps'],
                query_tokens_per_node=settings['query_tokens_per_node'],chunk_size=settings['compute_chunk_size'])
            model.head[-1]=nn.Linear(settings['hidden'],2)
        elif name=='ktgnn_risk':
            model=KTGNNRisk(features,self.edges,self.weights,hidden=settings['hidden'],dropout=settings['dropout'],steps=settings['completion_steps'])
            model.heads=TransferableClassificationHeads(settings['hidden'])
        elif name=='thgnn_risk':
            model=THGNNRisk(7258,data['tribe'],settings['hidden'],settings['dropout'],settings['contrastive_temperature'])
            model.head=nn.Linear(6*settings['hidden'],2)
        else:
            raise ValueError('Unknown classification architecture')
        self.model=model

    def forward(self,features,with_contrast=False):
        if self.name in {'gatv2','rgcn'}:
            return self.model(features,self.edges,self.edge_type,self.weights)
        if self.name=='ktgnn_risk':
            source,_,generated,_=self.model.components(features)
            return torch.where(self.model.vocal[:,None],source,generated)
        if self.name=='thgnn_risk':
            return self.model(features,with_contrast=with_contrast)
        return self.model(features)


def training_loss(model,features,rows,labels,class_weights,settings):
    if labels.shape!=rows.shape or labels.dtype!=torch.long or not ((labels==0)|(labels==1)).all():
        raise ValueError('Require known training labels only')
    if model.name=='ktgnn_risk':
        source,target,generated,dist=model.model.components(features)
        vocal=model.model.vocal[rows]
        if not vocal.any() or vocal.all():
            raise ValueError('Training must contain both input-defined domains')
        source_ce=F.cross_entropy(source[rows][vocal],labels[vocal],weight=class_weights)
        target_ce=F.cross_entropy(target[rows][~vocal],labels[~vocal],weight=class_weights)
        generated_ce=F.cross_entropy(generated[rows][~vocal],labels[~vocal],weight=class_weights)
        supervised=(source_ce+target_ce+generated_ce)/3
        # KL(teacher || generated), evaluated on known train nodes; both heads receive gradients.
        kl=F.kl_div(F.log_softmax(generated[rows][vocal],dim=1),F.softmax(source[rows][vocal],dim=1),reduction='batchmean')
        kl=kl+F.kl_div(F.log_softmax(generated[rows][~vocal],dim=1),F.softmax(target[rows][~vocal],dim=1),reduction='batchmean')
        objective=supervised+settings['kl_weight']*kl+settings['consistency_weight']*dist
        return objective,dict(train_weighted_ce=supervised,source_ce=source_ce,target_ce=target_ce,
                              generated_ce=generated_ce,categorical_kl=kl,distribution_consistency=dist)
    if model.name=='thgnn_risk':
        logits,contrast=model(features,with_contrast=True)
        ce=F.cross_entropy(logits[rows],labels,weight=class_weights)
        return ce+settings['contrastive_weight']*contrast,dict(train_weighted_ce=ce,contrastive_loss=contrast)
    ce=F.cross_entropy(model(features)[rows],labels,weight=class_weights)
    return ce,dict(train_weighted_ce=ce)


def cpu_state(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu_state(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(cpu_state(v) for v in x)
    return x
