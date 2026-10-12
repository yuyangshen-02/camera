"""Static scientific comparison tables, rendered from final aggregate metrics."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

NAMES={'zdoubleprime_formula':'Zdoubleprime formula','lr':'Linear Regression','rf':'Random Forest','xgb':'XGBoost','gatv2':'GATv2','rgcn':'R-GCN (weighted)','graph4mm_risk':'Graph4MM (adapt.)','ktgnn_risk':'KT-GNN (adapt.)','thgnn_risk':'TH-GNN (adapt.)'}


def font(size,bold=False):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)


def render(summary,path,columns,title):
    widths=[280,170,90]+[210]*len(columns);width=sum(widths)+64;height=1230;im=Image.new('RGB',(width,height),'white');d=ImageDraw.Draw(im);navy='#17334F';blue='#617F9E';line='#CDDCEB';x0=32;y0=125;rh=64
    d.text((32,25),title,font=font(31,True),fill=navy);d.text((32,76),'2024 inputs -> FY2025 score | fixed inherited split | verified final checkpoints',font=font(20),fill=blue)
    headings=['Model','Input','Epoch']+[label for _,label in columns]
    for row in range(13):
        x=x0;y=y0+row*rh
        for j,w in enumerate(widths):
            fill=navy if row==0 else '#EFF5FA' if row%2 else '#FFFFFF';d.rectangle((x,y,x+w,y+rh),fill=fill,outline=line,width=1)
            if row==0:text=headings[j]
            else:
                r=summary['rows'][row-1]
                if j==0:text=NAMES[r['model']]
                elif j==1:text=r['modality']+('+G' if r['use_graph'] else '')
                elif j==2:text=str(r['epochs']) if r['epochs'] is not None else '-'
                else:
                    v=r[columns[j-3][0]];text=f"{v['mean']:.4f}"+(f" ± {v['std']:.4f}" if r['n_runs']>1 else '')
            f=font(20 if j<3 else 18);bbox=d.textbbox((0,0),text,font=f)
            if bbox[2]-bbox[0]>w-8:f=font(16)
            d.text((x+w/2,y+rh/2),text,font=f,fill='white' if row==0 else navy,anchor='mm');x+=w
    m=summary['manifest'];count=m['supervised_counts']['test']['count'];risk=m['supervised_counts']['test']['risk'];train=m['supervised_counts']['train']['count']
    notes=[f'Risk=1 if Zdoubleprime <1.1; equality is non-risk. Test: {count} ({risk} risk / {count-risk} non-risk).',f'Train: {train}; all 5680 graph nodes and inherited split retained; unavailable target: 97 train / 20 test excluded.',
        'Neural: fresh initialization, final epoch15, one full-graph update/epoch, seeds17/23/42; ordinary LS fitted once.',
        'Mean ± sample SD (ddof=1). Classification thresholds regression scores; ROC-AUC/AP use negative predicted score.',
        f'Formula persistence: selected 2024 statements only; missing input formula uses train input-only median ({m["formula_test_imputed"]} test cases).',
        'EBIT reconstruction: TOTAL_PROFIT + FE_INTEREST_EXPENSE; retained earnings: SURPLUS_RESERVE + UNASSIGN_RPOFIT.',
        'No target imputation, early stopping, test tuning, or test-based checkpoint selection; independent reload of all29.',
        'Graph4MM/KT-GNN/TH-GNN are corporate adaptations; TH global relation remains a Wikipedia text proxy.',
        'Exploratory source-version/Wikipedia exceptions inherited. PR-AUC is average precision (AP).']
    y=y0+13*rh+23
    for note in notes:d.text((32,y),note,font=font(17),fill=blue);y+=25
    im.save(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('summary',type=Path);a=p.parse_args();s=json.loads(a.summary.read_text())
    render(s,a.summary.parent/'results.png',[('accuracy','Acc'),('auc','ROC-AUC'),('f1','Risk F1'),('rmse','RMSE'),('mae','MAE'),('r2','R2')],'Zdoubleprime 2025 - baseline comparison (neural: 15 epochs)')
    render(s,a.summary.parent/'classification_details.png',[('accuracy','Acc'),('auc','ROC-AUC'),('f1','Risk F1'),('precision','Precision'),('recall','Recall'),('pr_auc','PR-AUC (AP)'),('macro_f1','Macro-F1')],'Zdoubleprime 2025 - classification of regression scores')
    print(str(a.summary.parent/'results.png'))


if __name__=='__main__':main()
