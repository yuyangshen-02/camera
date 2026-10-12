"""Render fixed-cohort risk classification tables from verified aggregate JSON."""
import argparse
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

DISPLAY={'lr':'Logistic Reg.','rf':'Random Forest','xgb':'XGBoost','gatv2':'GATv2','rgcn':'R-GCN (weighted)',
         'graph4mm_risk':'Graph4MM (adapt.)','ktgnn_risk':'KT-GNN (adapt.)','thgnn_risk':'TH-GNN (adapt.)'}


def font(size,bold=False):
    name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    for path in ['/usr/share/fonts/truetype/dejavu/'+name,name]:
        try:return ImageFont.truetype(path,size)
        except OSError:pass
    return ImageFont.load_default()


def cell(draw,box,text,size=20,bold=False,color='#17324d'):
    f=font(size,bold)
    while draw.textbbox((0,0),text,font=f)[2]>box[2]-box[0]-12 and size>12:
        size-=1;f=font(size,bold)
    bounds=draw.textbbox((0,0),text,font=f)
    draw.text(((box[0]+box[2]-bounds[2])/2,(box[1]+box[3]-(bounds[3]-bounds[1]))/2-bounds[1]),text,font=f,fill=color)


def value(row,key):
    result=f"{row[key]['mean']:.4f}"
    return result+(f" ± {row[key]['std']:.4f}" if row['n_runs']>1 else '')


def render(summary,target):
    if target.exists():raise ValueError('Preserve existing rendered files')
    manifest=summary['manifest'];rows=summary['rows']
    if len(rows)!=11 or manifest['neural_epochs']!=15 or any(r['epochs']!=15 for r in rows if r['use_graph']):
        raise ValueError('Require the actual fixed-epoch15 table')
    task=manifest['task'];counts=manifest['supervised_counts'];test=counts['test'];train=counts['train']
    title='Audit risk 2025' if task=='audit' else 'Composite financial risk 2025'
    notes=[f"Risk = 1; probability >=0.5 predicts risk. Test: {test['companies']} companies ({test['positive']} risk / {test['negative']} non-risk).",
           f"Train: {train['companies']}; feature normalization: all 4135 inherited train companies; all 5680 graph nodes retained.",
           'Neural baselines: from scratch, final epoch15, one full-graph update per epoch. Fixed split; seeds 17/23/42; LR fitted once.',
           'Mean +/- sample SD (ddof=1). PR-AUC is average precision (AP). F1/Precision/Recall use risk class 1.',
           'Every reported checkpoint independently reloaded. No test tuning, early stopping, or test-based checkpoint selection.',
           'Graph4MM / KT-GNN / TH-GNN: corporate classification adaptations; TH global association is a Wikipedia text proxy.',
           'Exploratory input history; original financial-version and Wikipedia-revision limitations remain.']
    if task=='audit':notes.append('Missing labels: 12 original train + 5 original test companies excluded from supervision/metrics, retained as graph context.')
    else:notes.append('Negative label = no specified risk observed in current reviewed sources; event coverage is incomplete.')
    widths=[240,146,84,178,178,178,178,178,178,178]
    width=sum(widths)+64;top=110;header=60;rowheight=62;foot=top+header+len(rows)*rowheight+24
    image=Image.new('RGB',(width,foot+len(notes)*25+25),'white');draw=ImageDraw.Draw(image)
    draw.text((32,24),title+' - baseline comparison (15 epochs)',font=font(28,True),fill='#17324d')
    draw.text((32,70),'2024 inputs -> 2025 risk labels | fixed inherited cohorts | verified final checkpoints',font=font(18),fill='#647d96')
    columns=['Model','Input','Epoch','Acc','ROC-AUC','Risk F1','Precision','Recall','PR-AUC (AP)','Macro-F1']
    x=32
    for label,w in zip(columns,widths):
        draw.rectangle((x,top,x+w,top+header),fill='#17324d',outline='white')
        cell(draw,(x,top,x+w,top+header),label,size=20,color='white');x+=w
    keys=['accuracy','auc','f1','precision','recall','pr_auc','macro_f1']
    for i,row in enumerate(rows):
        y=top+header+i*rowheight;x=32
        texts=[DISPLAY[row['model']],row['modality']+('+G' if row['use_graph'] else ''),str(row['epochs']) if row['epochs'] else '—']+[value(row,k) for k in keys]
        for j,(text,w) in enumerate(zip(texts,widths)):
            draw.rectangle((x,y,x+w,y+rowheight),fill='#f0f5f9' if i%2==0 else 'white',outline='#d4dfe9')
            cell(draw,(x,y,x+w,y+rowheight),text,size=20 if j<3 else 18);x+=w
    for i,note in enumerate(notes):draw.text((32,foot+i*25),note,font=font(16),fill='#647d96')
    image.save(target)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('summaries',nargs='+',type=Path);a=p.parse_args()
    for path in a.summaries:
        render(json.loads(path.read_text()),path.parent/'results.png')
        print(str(path.parent/'results.png'),flush=True)


if __name__=='__main__':main()
