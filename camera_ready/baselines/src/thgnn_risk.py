"""TH-GNN investment-tribe / text-proxy regression adaptation, using PyTorch/PyG."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINConv
from torch_geometric.utils import scatter


class THGNNRisk(nn.Module):
    def __init__(self,input_width,arrays,hidden=64,dropout=.5,contrast_temperature=.07):
        super().__init__()
        self.hidden=hidden;self.dropout=dropout;self.temperature=contrast_temperature
        self.n=len(arrays['company_ids'])
        for key in ['tribe_batch','centers','local_edges','local_degree','sp_in','sp_out','spectral',
                    'global_edges','global_weights','tribe_sizes']:
            self.register_buffer(key,torch.from_numpy(arrays[key].copy()),persistent=False)
        seeds=torch.zeros(len(arrays['tribe_batch']),1,dtype=torch.float32)
        seeds[self.centers]=1
        self.register_buffer('root_flags',seeds,persistent=False)
        self.degree=nn.Embedding(513,16)
        self.path_in=nn.Embedding(8,16);self.path_out=nn.Embedding(8,16)
        self.company_type=nn.Embedding(2,32)
        # Original GIN num_layers=2 includes its input layer and one message layer.
        width=32+16+16+16+1+32
        mlp=nn.Sequential(nn.Linear(width,hidden),nn.BatchNorm1d(hidden),nn.ReLU(),nn.Linear(hidden,hidden),
                          nn.BatchNorm1d(hidden),nn.ReLU())
        self.local_gin=GINConv(mlp,eps=0.,train_eps=False)
        self.local_norm=nn.BatchNorm1d(hidden)
        self.readout_input=nn.Linear(width,hidden);self.readout_message=nn.Linear(hidden,hidden)
        self.attribute_projection=nn.Linear(input_width,hidden)
        self.attribute_attention=nn.Linear(2*hidden,hidden,bias=False)
        self.tribe_attention=nn.Linear(2*hidden,hidden,bias=False)
        self.fusion=nn.Linear(2*hidden,2*hidden)
        self.global_hidden=nn.Linear(2*hidden,2*hidden)
        self.head=nn.Linear(6*hidden,1)
        unit=torch.arange(self.n,dtype=torch.long)
        global_edges=torch.cat([self.global_edges,torch.stack([unit,unit])],dim=1)
        global_weights=torch.cat([self.global_weights,torch.ones(self.n)])
        self.register_buffer('propagation_edges',global_edges,persistent=False)
        self.register_buffer('propagation_weights',global_weights,persistent=False)

    def encode_tribes(self):
        features=torch.cat([self.spectral,self.degree(self.local_degree.clamp(0,512)),
            self.path_in(self.sp_in.clamp(-1,6)+1),self.path_out(self.sp_out.clamp(-1,6)+1),
            self.root_flags,self.company_type(torch.zeros_like(self.local_degree))],dim=1)
        hidden=F.relu(self.local_norm(self.local_gin(features,self.local_edges)))
        pooled_input=scatter(features,self.tribe_batch,dim=0,dim_size=self.n,reduce='sum')
        pooled_message=scatter(hidden,self.tribe_batch,dim=0,dim_size=self.n,reduce='sum')
        embedded=F.dropout(self.readout_input(pooled_input),self.dropout,self.training)
        embedded=embedded+F.dropout(self.readout_message(pooled_message),self.dropout,self.training)
        return F.normalize(embedded,p=2,dim=1,eps=1e-5)

    def propagate(self,x):
        source,target=self.propagation_edges
        denominator=scatter(self.propagation_weights,target,dim=0,dim_size=self.n,reduce='sum').clamp(min=1)
        weighted=x[source]*self.propagation_weights[:,None]
        return scatter(weighted,target,dim=0,dim_size=self.n,reduce='sum')/denominator[:,None]

    def forward(self,features,with_contrast=False):
        q=self.encode_tribes()
        if self.training and with_contrast:
            k=self.encode_tribes()
            tribe=(q+k)/2
            eligible=self.tribe_sizes>1
            if int(eligible.sum())>1:
                scores=k[eligible]@q[eligible].T/self.temperature
                targets=torch.arange(scores.shape[0],device=scores.device)
                contrast=(F.cross_entropy(scores,targets)+F.cross_entropy(scores.T,targets))/2
            else:contrast=q.sum()*0
        else:
            tribe=q;contrast=q.sum()*0
        attribute=self.attribute_projection(features)
        joint=torch.cat([attribute,tribe],dim=1)
        attention=torch.stack([self.attribute_attention(joint),self.tribe_attention(joint)],dim=-1)
        attention=F.softmax(F.leaky_relu(attention,.2),dim=-1)
        h0=self.fusion(torch.cat([attribute*attention[:,:,0],tribe*attention[:,:,1]],dim=1))
        h1=F.relu(F.dropout(self.propagate(h0),self.dropout,self.training))
        h2=self.propagate(self.global_hidden(h1))
        output=self.head(torch.cat([h0,h1,h2],dim=1)).squeeze(-1)
        return (output,contrast) if with_contrast else output


def train_step(model,optimizer,features,train_rows,train_target,contrast_weight=.01):
    if train_rows.shape!=train_target.shape or not torch.isfinite(train_target).all():
        raise ValueError('Require only finite original training labels')
    model.train();optimizer.zero_grad(set_to_none=True)
    predicted,contrast=model(features,with_contrast=True)
    mse=F.mse_loss(predicted[train_rows],train_target)
    objective=mse+contrast_weight*contrast
    if not torch.isfinite(objective):raise FloatingPointError('Nonfinite TH-GNN objective')
    objective.backward()
    gradient=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return float(objective.detach()),float(gradient),dict(train_normalized_mse=float(mse.detach()),
        contrastive_loss=float(contrast.detach()))
