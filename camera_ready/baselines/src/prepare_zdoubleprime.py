"""Audit FY2025 outcomes separately from fixed 2024 inputs; preserve all originals."""
import argparse,collections,csv,hashlib,io,json,math
from pathlib import Path
import zipfile


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def save(path,data):
    with Path(path).open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def number(v):
    try:
        f=float(v)
        return f if math.isfinite(f) else None
    except (ValueError,TypeError):return None


def score(b,i):
    fields=['TOTAL_ASSETS','TOTAL_LIABILITIES','TOTAL_CURRENT_ASSETS','TOTAL_CURRENT_LIAB','SURPLUS_RESERVE','UNASSIGN_RPOFIT','TOTAL_EQUITY']
    values={k:number(b.get(k)) if b else None for k in fields}
    values.update({k:number(i.get(k)) if i else None for k in ['TOTAL_PROFIT','FE_INTEREST_EXPENSE']})
    issues=['missing_'+k for k,v in values.items() if v is None]
    if b and i and b['reportDate'][:10]!=i['reportDate'][:10]:issues.append('statement_period_mismatch')
    for k in ['TOTAL_ASSETS','TOTAL_LIABILITIES']:
        if values[k] is not None and values[k]<=0:issues.append('nonpositive_'+k)
    if b and b.get('CURRENCY')!='CNY':issues.append('non_CNY_balance')
    if i and i.get('CURRENCY')!='CNY':issues.append('non_CNY_income')
    if issues:return None,values,issues
    v=values;a=v['TOTAL_ASSETS'];l=v['TOTAL_LIABILITIES']
    result=6.56*(v['TOTAL_CURRENT_ASSETS']-v['TOTAL_CURRENT_LIAB'])/a+3.26*(v['SURPLUS_RESERVE']+v['UNASSIGN_RPOFIT'])/a+6.72*(v['TOTAL_PROFIT']+v['FE_INTEREST_EXPENSE'])/a+1.05*v['TOTAL_EQUITY']/l
    if not math.isfinite(result):raise ValueError('Nonfinite score')
    return result,values,[]


def main():
    p=argparse.ArgumentParser();p.add_argument('--context',type=Path,required=True);a=p.parse_args()
    ctx=json.loads(a.context.read_text());out=Path(ctx['campaign'])/'prepared';out.mkdir()
    old=json.loads(Path(ctx['caches']['old_dataset']).read_text())
    policy=json.loads(Path(ctx['policy']).read_text())
    for k,path in ctx['caches'].items():
        if sha(path)!=policy['expected_cache_sha256'][k]:raise ValueError('Cache changed '+k)
    inherited=dict(collections.Counter(c['split'] for c in old['companies']))
    if inherited!={'train':4135,'test':1034,'unlabeled':511}:raise ValueError('Frozen split changed')
    with Path(ctx['old_target_csv']).open(encoding='utf-8-sig',newline='') as f:targets={r['company_id']:r for r in csv.DictReader(f)}
    requests=collections.defaultdict(dict)
    for e in old['evidence']:
        if e['modality']=='finance':
            table=e['source_id'].split('.csv:row:')[0]
            if table in ['资产负债表','利润表']:requests[table][int(e['provenance']['row'])]=e
    before=sha(ctx['raw_zip']);selected={};annual={};duplicated=[]
    with zipfile.ZipFile(ctx['raw_zip']) as z:
        for table in ['资产负债表','利润表']:
            member=next(n for n in z.namelist() if n.endswith('/'+table+'.csv'))
            with z.open(member) as f:
                reader=csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline=''))
                for row_no,r in enumerate(reader,2):
                    cid=r.get('secucode') or r.get('SECUCODE');period=r['reportDate'][:10];notice=r['NOTICE_DATE'][:10]
                    if row_no in requests[table]:
                        e=requests[table][row_no]
                        if cid!=e['company_id'] or period!=e['report_date'] or notice!=e['available_at'][:10]:raise ValueError('2024 source row identity differs')
                        if not(period.startswith('2024-') and '2024-01-01'<=notice<='2024-12-31'):raise ValueError('Unavailable prediction input')
                        for field in (['TOTAL_ASSETS','TOTAL_LIABILITIES','TOTAL_EQUITY','TOTAL_CURRENT_ASSETS','TOTAL_CURRENT_LIAB'] if table=='资产负债表' else ['TOTAL_PROFIT']):
                            idx=old['data']['financial_field_names'].index(table+'.'+field);expected=e['financial_values'][idx];actual=number(r.get(field))
                            if expected!=actual and not(expected is not None and actual is not None and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-6)):raise ValueError('2024 value differs')
                        selected[cid,table]=(row_no,r)
                    t=targets.get(cid)
                    if not t or period!='2025-12-31':continue
                    datekey='balance_2025_notice_date' if table=='资产负债表' else 'income_2025_notice_date'
                    if not notice or notice!=t.get(datekey,'')[:10] or notice>ctx['outcome_asof']:continue
                    comparison={'TOTAL_ASSETS':'assets_2025','TOTAL_LIABILITIES':'liabilities_2025','TOTAL_CURRENT_ASSETS':'current_assets_2025','TOTAL_CURRENT_LIAB':'current_liabilities_2025','SURPLUS_RESERVE':'surplus_reserve_2025','UNASSIGN_RPOFIT':'undistributed_profit_2025'} if table=='资产负债表' else {'NETPROFIT':'net_profit_2025'}
                    if any(number(r.get(k))!=number(t.get(v)) and not(number(r.get(k)) is not None and number(t.get(v)) is not None and math.isclose(number(r.get(k)),number(t.get(v)),rel_tol=1e-10,abs_tol=1e-5)) for k,v in comparison.items()):continue
                    key=cid,table
                    if key in annual:
                        relevant=['TOTAL_EQUITY'] if table=='资产负债表' else ['TOTAL_PROFIT','FE_INTEREST_EXPENSE']
                        if any(number(annual[key][1].get(k))!=number(r.get(k)) for k in relevant):raise ValueError('Ambiguous FY2025 relevant values')
                        duplicated.append(key)
                    annual[key]=(row_no,r)
    if sum(map(len,requests.values()))!=len(selected):raise ValueError('Unresolved 2024 input rows')
    after=sha(ctx['raw_zip'])
    if before!=after:raise ValueError('Raw source changed')
    records=[];coverage={s:collections.Counter() for s in inherited}
    for c in old['companies']:
        cid=c['company_id'];split=c['split'];record=dict(company_id=cid,split=split)
        for kind,source in [('input',selected),('outcome',annual)]:
            b=source.get((cid,'资产负债表'));i=source.get((cid,'利润表'))
            value,ingredients,issues=score(b[1] if b else None,i[1] if i else None)
            record[kind+'_score']=value;record[kind+'_ingredients']=ingredients;record[kind+'_issues']=issues
            for name,item in [('balance',b),('income',i)]:
                record[kind+'_'+name+'_source']={k:item[1].get(k) for k in ['reportDate','NOTICE_DATE','UPDATE_DATE','CURRENCY','ORG_TYPE','REPORT_TYPE']}|{'row':item[0]} if item else None
            coverage[split][kind+'_computable']+=value is not None
            for reason in issues:coverage[split][kind+':'+reason]+=1
        record['supervised']=split in ['train','test'] and record['outcome_score'] is not None
        record['risk_label']=int(record['outcome_score']<1.1) if record['supervised'] else -1
        coverage[split]['companies']+=1;coverage[split]['supervised']+=record['supervised'];coverage[split]['risk']+=record['risk_label']==1
        records.append(record)
    audit=dict(status='prepared',policy_sha256=sha(ctx['policy']),dataset_sha256=sha(ctx['caches']['old_dataset']),raw_zip_sha256_before=before,raw_zip_sha256_after=after,old_target_csv_sha256=sha(ctx['old_target_csv']),inherited_split_counts=inherited,coverage=coverage,selected_2024_rows_verified=len(selected),annual_2025_rows_verified=len(annual),identical_duplicate_annual_rows=len(duplicated),label_imputation=False,ebit_policy=policy['ebit_policy'],retained_policy=policy['retained_policy'],no_target_resplit=True,raw_ingredients_export_allowed=False)
    save(out/'ingredients_server_only.json',records);audit['ingredients_sha256']=sha(out/'ingredients_server_only.json');save(out/'audit.json',audit)
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':main()
