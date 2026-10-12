"""KT-GNN adaptation: text-rich/text-missing domains and continuous ZChina.

DAFC and DAMP follow the paper's equations 2–10. DTC transfers source linear
head parameters through an MLP; Gaussian KL with fixed unit variance replaces
categorical KL. Domains come from input text presence, never labels or splits.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax


def completion_frontiers(edges, vocal, steps):
    known = vocal.clone()
    frontiers = []
    for _ in range(steps):
        keep = known[edges[0]] & ~known[edges[1]]
        e = edges[:, keep]
        new = e[1].unique()
        frontiers.append((e, keep, new))
        known[new] = True
    return frontiers, known


class FeatureComplementor(nn.Module):
    def __init__(self, dim_o, dim_u, width=64, steps=4):
        super().__init__()
        self.input_o = nn.Linear(dim_o, width, bias=False)
        self.input_u = nn.Linear(dim_u, width, bias=False)
        self.domain_map = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(2*width, width, bias=False)
        self.source = nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(steps)])
        self.target = nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(steps)])
        self.attention = nn.ModuleList([nn.Linear(2*width,1,bias=False) for _ in range(steps)])

    def forward(self, observed, incomplete, vocal, frontiers, edge_weights):
        o = self.input_o(observed)
        u = self.input_u(incomplete) * vocal[:,None]
        delta = self.domain_map(o[vocal].mean(0)-o[~vocal].mean(0))
        completed = torch.zeros_like(vocal)
        for hop,(edges,keep,new) in enumerate(frontiers):
            if not len(new):
                continue
            sender,receiver = edges
            source_u = u[sender]
            if hop == 0:
                shift = torch.tanh(self.gate(torch.cat([source_u,delta.expand_as(source_u)],1))) * delta
                source_u = source_u - shift
            score = self.attention[hop](F.leaky_relu(torch.cat([
                self.source[hop](o[sender]),self.target[hop](o[receiver])],1),negative_slope=.1)).squeeze(-1)
            a = softmax(score+edge_weights[keep].log(),receiver,num_nodes=len(u))
            estimates = torch.zeros_like(u).index_add(0,receiver,source_u*a[:,None])
            u = u.index_copy(0,new,estimates[new])
            completed[new] = True
        # Unreachable silent nodes retain the original zero missing text vector.
        difference = u[vocal].mean(0)-u[completed].mean(0) if completed.any() else delta
        consistency = (delta-difference).square().mean()
        return torch.cat([o,u],1),consistency


class DomainAdaptedMessagePassing(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gate_vocal = nn.Linear(hidden*2,hidden,bias=False)
        self.gate_silent = nn.Linear(hidden*2,hidden,bias=False)
        self.project_vocal = nn.Linear(hidden,hidden,bias=False)
        self.project_silent = nn.Linear(hidden,hidden,bias=False)
        self.attention_vocal = nn.Linear(hidden,1,bias=False)
        self.attention_silent = nn.Linear(hidden,1,bias=False)

    def calibrated_messages(self,h,edges,vocal):
        sender,receiver=edges
        delta=h[vocal].mean(0)-h[~vocal].mean(0)
        support=torch.cat([h,delta.expand_as(h)],1)
        gate=torch.where(vocal[:,None],torch.tanh(self.gate_vocal(support)),
                         torch.tanh(self.gate_silent(support)))
        cross=vocal[sender]!=vocal[receiver]
        sign=torch.where(vocal[receiver],1.,-1.)
        calibrated=h[sender]+cross[:,None]*sign[:,None]*gate[sender]*delta
        return calibrated

    def forward(self,h,edges,weights,vocal):
        sender,receiver=edges
        source=self.calibrated_messages(h,edges,vocal)
        v=self.project_vocal(source);s=self.project_silent(source)
        source=torch.where(vocal[receiver,None],v,s)
        target=torch.where(vocal[:,None],self.project_vocal(h),self.project_silent(h))[receiver]
        pair=F.leaky_relu(source+target,negative_slope=.1)
        score=torch.where(vocal[receiver],self.attention_vocal(pair).squeeze(-1),
                          self.attention_silent(pair).squeeze(-1))
        a=softmax(score+weights.log(),receiver,num_nodes=len(h))
        return torch.zeros_like(h).index_add(0,receiver,source*a[:,None])


class TransferableRegressionHeads(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.source=nn.Linear(hidden,1)
        self.target=nn.Linear(hidden,1)
        self.transform=nn.Sequential(nn.Linear(hidden+1,hidden*2),nn.ReLU(),nn.Linear(hidden*2,hidden+1))

    def forward(self,h):
        parameters=torch.cat([self.source.weight.flatten(),self.source.bias])
        transformed=self.transform(parameters)
        generated=F.linear(h,transformed[:-1].unsqueeze(0),transformed[-1:]).squeeze(-1)
        return self.source(h).squeeze(-1),self.target(h).squeeze(-1),generated


class KTGNNRisk(nn.Module):
    def __init__(self,features,edges,weights,hidden=128,dropout=.3,steps=4):
        super().__init__()
        if features.shape[1]!=7258 or hidden%2 or not torch.isfinite(features).all():
            raise ValueError("Require the unchanged shared Fin+TV cache and even hidden width")
        vocal=features[:,-2].bool().cpu()
        if not vocal.any() or vocal.all():
            raise ValueError("Need text-rich and text-missing domains")
        self.register_buffer('vocal',vocal,persistent=False)
        self.register_buffer('presence',features[:,-2:].clone(),persistent=False)
        original=edges.cpu()
        weights=weights.cpu()
        frontiers,known=completion_frontiers(original,vocal,steps)
        self.steps=steps
        for hop,(e,keep,new) in enumerate(frontiers):
            for name,value in [('edges',e),('keep',keep),('new',new)]:
                self.register_buffer(f'completion_{hop}_{name}',value,persistent=False)
        nodes=torch.arange(len(features))
        nonself=original[0]!=original[1]
        self.register_buffer('edges',torch.cat([original[:,nonself],torch.stack([nodes,nodes])],1),persistent=False)
        self.register_buffer('weights',torch.cat([weights[nonself],weights.new_ones(len(nodes))]),persistent=False)
        self.register_buffer('completion_weights',weights,persistent=False)
        self.context_statistics=dict(vocal=int(vocal.sum()),silent=int((~vocal).sum()),
            definition='text presence == 1 versus == 0; independent of labels and split',
            completion_nodes_by_hop=[len(new) for _,_,new in frontiers],
            silent_unreachable_after_four_steps=int((~known).sum()),original_edges=edges.shape[1],
            message_edges_including_self=self.edges.shape[1])
        self.complementor=FeatureComplementor(3674,3584,hidden//2,steps)
        self.layers=nn.ModuleList([DomainAdaptedMessagePassing(hidden) for _ in range(2)])
        self.norms=nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.dropout=nn.Dropout(dropout)
        self.heads=TransferableRegressionHeads(hidden)

    def components(self,features):
        if features.shape!=(len(self.vocal),7258) or not torch.equal(features[:,-2:],self.presence):
            raise ValueError('Domain definition differs from input cache')
        # Same feature values, reordered into common and missing text blocks.
        common=torch.cat([features[:,:88],features[:,3672:]],1)
        frontiers=[tuple(getattr(self,f'completion_{hop}_{key}') for key in ['edges','keep','new'])
                   for hop in range(self.steps)]
        h,dist=self.complementor(common,features[:,88:3672],self.vocal,frontiers,self.completion_weights)
        for layer,norm in zip(self.layers,self.norms):
            h=self.dropout(F.relu(norm(layer(h,self.edges,self.weights,self.vocal))))
        source,target,generated=self.heads(h)
        return source,target,generated,dist

    def forward(self,features):
        source,_,generated,_=self.components(features)
        return torch.where(self.vocal,source,generated)


def loss_components(model,features,train_rows,train_target):
    source,target,generated,dist=model.components(features)
    vocal=model.vocal[train_rows]
    if not vocal.any() or vocal.all() or not torch.isfinite(train_target).all():
        raise ValueError('Require finite training labels in both input-defined domains')
    source_mse=(source[train_rows][vocal]-train_target[vocal]).square().mean()
    target_mse=(target[train_rows][~vocal]-train_target[~vocal]).square().mean()
    transferred_mse=(generated[train_rows][~vocal]-train_target[~vocal]).square().mean()
    # KL(N(mu_a,1)||N(mu_b,1)) = .5*(mu_a-mu_b)^2; no invented class probabilities.
    kl=.5*(source[train_rows][vocal]-generated[train_rows][vocal]).square().mean()
    kl=kl+.5*(target[train_rows][~vocal]-generated[train_rows][~vocal]).square().mean()
    supervised=(source_mse+target_mse+transferred_mse)/3
    total=supervised+kl+dist
    predicted=torch.where(vocal,source[train_rows],generated[train_rows])
    train_mse=(predicted-train_target).square().mean()
    return total,dict(train_normalized_mse=train_mse,supervised_mse=supervised,
        source_mse=source_mse,target_mse=target_mse,transferred_mse=transferred_mse,
        gaussian_kl=kl,distribution_consistency=dist)


def train_step(model,optimizer,features,train_rows,train_target):
    model.train();optimizer.zero_grad(set_to_none=True)
    loss,components=loss_components(model,features,train_rows,train_target)
    if not torch.isfinite(loss):raise FloatingPointError('Non-finite KT-GNN objective')
    loss.backward()
    norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()),float(norm.detach()),{k:float(v.detach()) for k,v in components.items()}
