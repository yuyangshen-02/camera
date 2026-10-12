import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

"""Mechanism checks for sparse HDA, MM-QFormer masks, and train-label isolation."""
import copy
import unittest

import torch

from graph4mm_risk import Graph4MMRisk, HopDiffusedAttention, company_context, modality_edges, train_step


class Graph4MMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_sparse_diffusion_matches_dense_powers_and_gradients(self):
        torch.manual_seed(17)
        layer=HopDiffusedAttention(4,2,.1,4).double()
        observed=torch.tensor([True,True,True,False])
        edges,weights=modality_edges(torch.tensor([[0,1,0],[1,2,1]]),torch.tensor([.3,1.,1.],dtype=torch.float64),observed)
        h=torch.randn(4,4,dtype=torch.float64,requires_grad=True)
        sparse=layer(h,edges,weights,observed)
        a=layer.attention(h*observed[:,None],edges,weights)
        dense=torch.zeros(4,4,dtype=torch.float64)
        dense.index_put_((edges[1],edges[0]),a,accumulate=True)
        x=h*observed[:,None]
        expected=x+sum(.1*.9**k*(torch.linalg.matrix_power(dense,k)@x) for k in range(4))
        expected=expected*observed[:,None]
        torch.testing.assert_close(sparse,expected,rtol=1e-10,atol=1e-10)
        g1=torch.autograd.grad(sparse.square().sum(),(h,layer.query.weight,layer.key.weight),retain_graph=True)
        g2=torch.autograd.grad(expected.square().sum(),(h,layer.query.weight,layer.key.weight))
        for a,b in zip(g1,g2):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-9)

    def test_two_hop_information_and_original_direction(self):
        layer=HopDiffusedAttention(1,1,.1,3)
        with torch.no_grad():layer.query.weight.zero_();layer.key.weight.zero_()
        observed=torch.ones(3,dtype=torch.bool)
        e,w=modality_edges(torch.tensor([[0,1],[1,2]]),torch.ones(2),observed)
        h=torch.tensor([[1.],[0.],[0.]])
        result=layer(h,e,w,observed)
        self.assertGreater(result[2].item(),0)
        reverse=layer(h,e.flip(0),w,observed)
        self.assertEqual(reverse[2].item(),0)
        self.assertAlmostEqual(result[2].item(),.1*.9**2/4,places=7)

    def test_isolates_and_missing_nodes(self):
        layer=HopDiffusedAttention(2,1,.1,4)
        observed=torch.tensor([True,False])
        e,w=modality_edges(torch.empty(2,0,dtype=torch.long),torch.empty(0),observed)
        h=torch.tensor([[2.,3.],[50.,-50.]])
        expected=torch.tensor([[2.,3.],[0.,0.]])*(1+sum(.1*.9**k for k in range(4)))
        torch.testing.assert_close(layer(h,e,w,observed),expected)

    def test_context_is_directed_unique_observed_and_self_first(self):
        edges=torch.tensor([[0,0,1,2],[1,1,2,1]])
        context=company_context(edges,torch.tensor([True,True,False,False]))
        self.assertEqual(context['indices'][1,:2].tolist(),[1,0])
        self.assertEqual(context['counts'].tolist(),[1,2,1,0])
        self.assertTrue(context['missing'][3,0])
        self.assertFalse(context['padding'][3,0])
        self.assertEqual(context['indices'][2,0].item(),1)

    def sample(self,missing=False):
        torch.manual_seed(23)
        x=torch.randn(7,7258)
        x[:,-2:]=0 if missing else torch.tensor([[1,1],[1,0],[0,1],[0,0],[1,1],[0,0],[0,0]])
        x[x[:,-2]==0,88:3672]=0
        x[x[:,-1]==0,3672:7256]=0
        edges=torch.tensor([[0,1,2,4,0],[1,2,3,0,4]])
        return x,edges,torch.ones(edges.shape[1])

    def test_all_missing_modalities_are_finite(self):
        x,e,w=self.sample(True)
        model=Graph4MMRisk(x,e,w,hidden=8,heads=2,dropout=0,chunk_size=3)
        self.assertTrue(torch.isfinite(model(x)).all())
        self.assertEqual(model.context_statistics['vision']['companies_without_context'],7)

    def test_chunking_does_not_change_evaluation(self):
        x,e,w=self.sample()
        model=Graph4MMRisk(x,e,w,hidden=8,heads=2,dropout=0,chunk_size=2).eval()
        first=model(x)
        model.chunk_size=100
        torch.testing.assert_close(first,model(x),rtol=1e-5,atol=1e-6)

    def test_gradients_reach_both_modalities_and_queries(self):
        x,e,w=self.sample()
        model=Graph4MMRisk(x,e,w,hidden=8,heads=2,dropout=0,chunk_size=3)
        opt=torch.optim.AdamW(model.parameters(),lr=.01)
        loss,norm=train_step(model,opt,x,torch.tensor([0,1,2,3]),torch.tensor([-1.,0.,1.,.5]))
        self.assertGreater(norm,0)
        for p in [model.text_proj.weight,model.vision_proj.weight,model.query_tokens,
                  model.layers[0].shared.in_proj_weight,model.layers[0].cross.in_proj_weight]:
            self.assertGreater(p.grad.abs().sum().item(),0)

    def test_heldout_labels_cannot_affect_updates(self):
        x,e,w=self.sample()
        first=Graph4MMRisk(x,e,w,hidden=8,heads=2,dropout=0,chunk_size=3)
        second=copy.deepcopy(first)
        train=torch.tensor([0,1,4])
        y=torch.arange(7,dtype=torch.float32);changed=y.clone();changed[[2,3,5,6]]=float('nan')
        train_step(first,torch.optim.AdamW(first.parameters()),x,train,y[train])
        train_step(second,torch.optim.AdamW(second.parameters()),x,train,changed[train])
        for a,b in zip(first.parameters(),second.parameters()):torch.testing.assert_close(a,b)


if __name__=='__main__':unittest.main()
