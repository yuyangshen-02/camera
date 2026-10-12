import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

"""Checks for KT-GNN feature completion, domain shifts, and regression transfer."""
import copy
import unittest
import torch

from ktgnn_risk import (FeatureComplementor,DomainAdaptedMessagePassing,KTGNNRisk,
    TransferableRegressionHeads,completion_frontiers,loss_components,train_step)


class KTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_directed_multi_hop_completion_and_disconnected_node(self):
        e=torch.tensor([[0,1],[1,2]])
        vocal=torch.tensor([True,False,False,False])
        frontiers,known=completion_frontiers(e,vocal,2)
        self.assertEqual([x[2].tolist() for x in frontiers],[[1],[2]])
        self.assertEqual(known.tolist(),[True,True,True,False])
        layer=FeatureComplementor(1,1,1,2)
        with torch.no_grad():
            for p in layer.parameters():p.zero_()
            layer.input_o.weight.fill_(1);layer.input_u.weight.fill_(1)
        _,u=layer(torch.tensor([[1.],[1.],[1.],[1.]]),torch.tensor([[2.],[0.],[0.],[0.]]),
                  vocal,frontiers,torch.ones(2))
        result,_=layer(torch.ones(4,1),torch.tensor([[2.],[0.],[0.],[0.]]),vocal,frontiers,torch.ones(2))
        torch.testing.assert_close(result[:,1],torch.tensor([2.,2.,2.,0.]))
        self.assertEqual(u.item(),0)
        reversed_frontiers,_=completion_frontiers(e.flip(0),vocal,2)
        self.assertEqual(sum(x[0].shape[1] for x in reversed_frontiers),0)

    def test_cross_domain_calibration_preserves_within_domain_messages(self):
        layer=DomainAdaptedMessagePassing(1)
        with torch.no_grad():
            layer.gate_vocal.weight.fill_(1);layer.gate_silent.weight.fill_(1)
        h=torch.tensor([[4.],[1.]])
        vocal=torch.tensor([True,False])
        e=torch.tensor([[0,1,0,1],[0,1,1,0]])
        result=layer.calibrated_messages(h,e,vocal)
        torch.testing.assert_close(result[:2],h)
        self.assertLess(result[2].item(),4)
        self.assertGreater(result[3].item(),1)

    def test_generated_head_depends_on_source_parameters(self):
        heads=TransferableRegressionHeads(4)
        h=torch.randn(3,4)
        first=heads(h)[2]
        with torch.no_grad():heads.source.weight.add_(1)
        second=heads(h)[2]
        self.assertGreater((first-second).abs().max().item(),1e-6)

    def sample(self):
        torch.manual_seed(42)
        x=torch.randn(6,7258)
        x[:,-2:]=torch.tensor([[1,1],[0,0],[0,1],[1,0],[0,0],[0,0]])
        x[x[:,-2]==0,88:3672]=0;x[x[:,-1]==0,3672:7256]=0
        edges=torch.tensor([[0,1,2,3,4],[1,2,3,4,0]])
        return x,edges,torch.tensor([1.,.5,.3,1.,.9])

    def test_gaussian_kl_formula_and_finite_missing_node(self):
        x,e,w=self.sample();model=KTGNNRisk(x,e,w,hidden=8,dropout=0)
        rows=torch.tensor([0,1,2,3]);target=torch.zeros(4)
        loss,parts=loss_components(model,x,rows,target)
        source,t,g,_=model.components(x);v=model.vocal[rows]
        kl=torch.distributions.kl_divergence(
            torch.distributions.Normal(source[rows][v],1),torch.distributions.Normal(g[rows][v],1)).mean()
        kl+=torch.distributions.kl_divergence(
            torch.distributions.Normal(t[rows][~v],1),torch.distributions.Normal(g[rows][~v],1)).mean()
        torch.testing.assert_close(parts['gaussian_kl'],kl)
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(model(x)).all())
        self.assertEqual(model.context_statistics['silent_unreachable_after_four_steps'],1)

    def test_domains_are_text_presence_independent_of_label(self):
        x,e,w=self.sample();model=KTGNNRisk(x,e,w,hidden=8,dropout=0)
        self.assertEqual(model.vocal.tolist(),[True,False,False,True,False,False])
        self.assertTrue(torch.equal(model.presence,x[:,-2:]))
        changed=x.clone();changed[1,-2]=1
        with self.assertRaises(ValueError):model(changed)

    def test_gradients_reach_completion_domain_and_transfer(self):
        x,e,w=self.sample();model=KTGNNRisk(x,e,w,hidden=8,dropout=0)
        rows=torch.tensor([0,1,2,3]);target=torch.tensor([-1.,0.,.5,1.])
        loss,norm,parts=train_step(model,torch.optim.AdamW(model.parameters()),x,rows,target)
        for p in [model.complementor.domain_map.weight,model.complementor.gate.weight,
                  model.layers[0].gate_vocal.weight,model.heads.transform[0].weight]:
            self.assertGreater(p.grad.abs().sum().item(),0)
        self.assertGreater(norm,0)

    def test_heldout_labels_have_no_effect_on_update(self):
        x,e,w=self.sample();a=KTGNNRisk(x,e,w,hidden=8,dropout=0);b=copy.deepcopy(a)
        rows=torch.tensor([0,1,3]);labels=torch.arange(6,dtype=torch.float32)
        changed=labels.clone();changed[[2,4,5]]=float('nan')
        train_step(a,torch.optim.AdamW(a.parameters()),x,rows,labels[rows])
        train_step(b,torch.optim.AdamW(b.parameters()),x,rows,changed[rows])
        for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa,pb)


if __name__=='__main__':unittest.main()
