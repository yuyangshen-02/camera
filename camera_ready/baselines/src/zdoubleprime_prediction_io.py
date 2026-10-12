"""Numeric CSV I/O, compatible with preserved NumPy2 scalar-repr training outputs."""
import csv
from pathlib import Path
import numpy as np


def value(s):
    s=str(s).strip()
    if s.startswith('np.float64(') and s.endswith(')'):s=s[len('np.float64('):-1]
    # float parsing only; never eval a preserved CSV cell.
    result=float(s)
    if not np.isfinite(result):raise ValueError('Nonfinite CSV value')
    return result


def read_predictions(path,data):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:records=list(csv.DictReader(f))
    rows=data['test_rows']
    if len(records)!=len(rows):raise ValueError('Wrong test count')
    output=[]
    for i,r in zip(rows,records):
        prediction=value(r['predicted_zdoubleprime'])
        if r['company_id']!=data['company_ids'][i] or r['split']!='test' or value(r['actual_zdoubleprime'])!=data['targets'][i] or int(r['risk_label'])!=int(data['targets'][i]<1.1) or int(r['predicted_risk'])!=int(prediction<1.1):raise ValueError('Prediction/label contract differs')
        output.append(prediction)
    return np.asarray(output,dtype=np.float64)


def predictions(path,data,values):
    values=np.asarray(values,dtype=np.float64);rows=data['test_rows']
    if values.shape!=(len(rows),) or not np.isfinite(values).all():raise ValueError('Invalid prediction shape/value')
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['company_id','split','actual_zdoubleprime','predicted_zdoubleprime','risk_label','predicted_risk'])
        for i,p in zip(rows,values):w.writerow([data['company_ids'][i],'test',repr(float(data['targets'][i])),repr(float(p)),int(data['targets'][i]<1.1),int(p<1.1)])
