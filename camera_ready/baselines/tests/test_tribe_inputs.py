import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import copy
import unittest
import numpy as np
import torch

from tribe_inputs import build_tribes,graph_content_sha
from thgnn_risk import THGNNRisk,train_step


def fixture():
    return dict(companies=[dict(company_id=str(i),name=name,legal_name=name+'有限公司',target_value=i)
        for i,name in enumerate(['甲方科技','乙方能源','丙方投资','丁方集团'])],
        relations=[dict(source_company_id='0',target_company_id='1',type='investment',record_id='a'),
            dict(source_company_id='1',target_company_id='2',type='investment',record_id='b')],
        evidence=[dict(evidence_id='wiki:0',company_id='0',modality='text',source_kind='wikipedia_latest_exploratory',
            text='乙方能源与丙方投资合作',available_at='2024-10-01')])


class TribeTests(unittest.TestCase):
    def test_investor_direction_and_singleton(self):
        a,p,documents=build_tribes(fixture(),['0','1','2','3'])
        self.assertEqual(a['tribe_sizes'].tolist(),[3,3,3,1])
        root=a['centers'][0]
        self.assertEqual(a['sp_out'][root:root+3].tolist(),[0,1,2])
        self.assertEqual(a['sp_in'][root:root+3].tolist(),[0,-1,-1])
        self.assertEqual(p['canonical_directed_investment_pairs'],2)
        self.assertFalse(p['global_text_graph']['true_news_graph'])
        self.assertEqual(p['global_text_graph']['undirected_pairs'],3)
        self.assertEqual(documents[0]['linked_company_ids'],['0','1','2'])

    def test_labels_and_splits_cannot_change_graphs(self):
        raw=fixture();a,_,_=build_tribes(raw,['0','1','2','3'])
        changed=copy.deepcopy(raw)
        for i,c in enumerate(changed['companies']):c.update(target_value=999-i,split='test',label=1)
        b,_,_=build_tribes(changed,['0','1','2','3'])
        self.assertEqual(graph_content_sha(a),graph_content_sha(b))

    def test_propagation_matches_weighted_receiver_mean(self):
        a,_,_=build_tribes(fixture(),['0','1','2','3'])
        m=THGNNRisk(7,a,hidden=8)
        x=torch.arange(8,dtype=torch.float32).reshape(4,2)
        actual=m.propagate(x)
        expected=torch.stack([x[:3].mean(0)]*3+[x[3]])
        torch.testing.assert_close(actual,expected)

    def test_gradient_and_reload_include_local_and_global_structure(self):
        torch.manual_seed(17)
        a,_,_=build_tribes(fixture(),['0','1','2','3'])
        m=THGNNRisk(7,a,hidden=8)
        optimizer=torch.optim.AdamW(m.parameters(),lr=.001)
        x=torch.randn(4,7)
        loss,gradient,parts=train_step(m,optimizer,x,torch.tensor([0,1]),torch.tensor([.1,-.3]))
        self.assertTrue(np.isfinite(loss+gradient))
        for module in [m.local_gin,m.attribute_projection,m.global_hidden,m.tribe_attention]:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None),0.)
        m.eval();reloaded=THGNNRisk(7,a,hidden=8);reloaded.load_state_dict(m.state_dict(),strict=True);reloaded.eval()
        with torch.no_grad():torch.testing.assert_close(m(x),reloaded(x))
        self.assertEqual(m(x).shape,(4,))


if __name__=='__main__':unittest.main()
