"""Unchanged scalar corporate graph bodies with the new continuous target."""
import torch
from torch import nn
from torch.nn import functional as F
from gnn_models import GraphRegressor,message_weights
from graph4mm_risk import Graph4MMRisk
from ktgnn_risk import KTGNNRisk,loss_components
from thgnn_risk import THGNNRisk


class Regressor(nn.Module):
    def __init__(self,name,data,settings):
        super().__init__();self.name=name
        self.register_buffer('edges',torch.from_numpy(data['graph']['edge_index'].copy()).T.contiguous(),persistent=False)
        self.register_buffer('edge_type',torch.from_numpy(data['graph']['edge_type'].copy()),persistent=False)
        self.register_buffer('weights',message_weights(self.edge_type,torch.from_numpy(data['graph']['edge_similarity'].copy())),persistent=False)
        features=torch.from_numpy(data['features']['Fin+TV'])
        if name in ['gatv2','rgcn']:self.model=GraphRegressor(name,7258,settings['hidden'],settings['dropout'],settings['gat_heads'])
        elif name=='graph4mm_risk':self.model=Graph4MMRisk(features,self.edges,self.weights,hidden=settings['hidden'],heads=settings['heads'],dropout=settings['dropout'],alpha=settings['alpha'],steps=settings['diffusion_steps'],query_tokens_per_node=settings['query_tokens_per_node'],chunk_size=settings['compute_chunk_size'])
        elif name=='ktgnn_risk':self.model=KTGNNRisk(features,self.edges,self.weights,hidden=settings['hidden'],dropout=settings['dropout'],steps=settings['completion_steps'])
        elif name=='thgnn_risk':self.model=THGNNRisk(7258,data['tribe'],settings['hidden'],settings['dropout'],settings['contrastive_temperature'])
        else:raise ValueError('Unknown regressor')

    def forward(self,features,with_contrast=False):
        if self.name in ['gatv2','rgcn']:return self.model(features,self.edges,self.edge_type,self.weights)
        if self.name=='thgnn_risk':return self.model(features,with_contrast=with_contrast)
        return self.model(features)


def objective(model,features,rows,target,settings):
    if model.name=='ktgnn_risk':return loss_components(model.model,features,rows,target)
    if model.name=='thgnn_risk':
        output,contrast=model(features,with_contrast=True);mse=F.mse_loss(output[rows],target)
        return mse+settings['contrastive_weight']*contrast,dict(train_normalized_mse=mse,contrastive_loss=contrast)
    mse=F.mse_loss(model(features)[rows],target)
    return mse,dict(train_normalized_mse=mse)


def cpu_state(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu_state(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return type(x)(cpu_state(v) for v in x)
    return x


def infer(model,features,data):
    model.eval()
    with torch.inference_mode():values=model(features).cpu().numpy()[data['test_rows']].astype('float64')
    return values*data['target_scale']+data['target_mean']
