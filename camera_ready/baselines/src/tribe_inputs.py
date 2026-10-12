"""Label-free investment tribes and auditable company co-mentions in real text."""
from collections import Counter, defaultdict, deque
import hashlib
import json
import re
import unicodedata

import numpy as np


def normalized(text):
    return unicodedata.normalize('NFKC',str(text)).strip()


def text_links(raw, company_ids):
    """Wikipedia is explicitly a text proxy, never an invented news event."""
    rows={company_id:i for i,company_id in enumerate(company_ids)}
    aliases=defaultdict(set)
    for company in raw['companies']:
        for key in ['legal_name','name']:
            alias=normalized(company.get(key,''))
            if len(alias)>=3:
                aliases[alias].add(company['company_id'])
    unique={alias:next(iter(ids)) for alias,ids in aliases.items() if len(ids)==1}
    matcher=re.compile('|'.join(re.escape(a) for a in sorted(unique,key=lambda a:(-len(a),a)))) if unique else None
    pairs=Counter();audit=[];seen=set();source_counts=Counter()
    for evidence in raw['evidence']:
        if evidence['modality']!='text':continue
        identity=evidence['evidence_id']
        if identity in seen:raise ValueError('Duplicate text evidence identity')
        seen.add(identity)
        source_counts[evidence.get('source_kind','unknown')]+=1
        text=normalized(evidence.get('text',''))
        if not text:continue
        mentions={unique[m.group()] for m in matcher.finditer(text)} if matcher else set()
        owner=evidence.get('company_id')
        linked=set(mentions)
        if owner in rows:linked.add(owner)
        linked=sorted(c for c in linked if c in rows)
        for j,a in enumerate(linked):
            for b in linked[j+1:]:pairs[(rows[a],rows[b])]+=1
        if len(linked)>1:
            audit.append(dict(evidence_id=identity,source_kind=evidence.get('source_kind'),
                available_at=evidence.get('available_at'),historical_verified=evidence.get('historical_verified',False),
                source_id=evidence.get('source_id'),owner_company_id=owner,
                explicitly_mentioned_company_ids=sorted(mentions),linked_company_ids=linked,
                text_sha256=hashlib.sha256(evidence.get('text','').encode()).hexdigest(),
                canonicalurl=evidence.get('provenance',{}).get('canonicalurl'),
                interpretation='same real document; owner is original dataset association; not verified news event'))
    edges=[];weights=[]
    for (a,b),count in sorted(pairs.items()):
        edges.extend([(a,b),(b,a)]);weights.extend([count,count])
    return np.asarray(edges,dtype=np.int64).reshape(-1,2).T,np.asarray(weights,dtype=np.float32),audit,dict(
        graph_kind='real-document company association; Wikipedia text proxy for news graph',
        true_news_graph=False,source_counts=dict(source_counts),text_records=len(seen),
        unique_aliases=len(unique),ambiguous_aliases_excluded=sum(len(v)>1 for v in aliases.values()),
        undirected_pairs=len(pairs),directed_edges=len(edges),linked_documents=len(audit),
        matching='NFKC, unique company full/short names >=3 characters; exact longest-first nonoverlapping matches',
        limitations='No semantic similarity or fabricated events; no simplified/traditional conversion; current exploratory web version checks deferred',
        weights='number of actual original documents associating the company pair',
        labels_used=False)


def distances(adjacency,root,nodes):
    result={root:0};queue=deque([root])
    while queue:
        node=queue.popleft()
        for other in sorted(adjacency[node]):
            if other in nodes and other not in result:
                result[other]=result[node]+1;queue.append(other)
    return result


def spectral_position(n,edges,width=32):
    result=np.zeros((n,width),dtype=np.float32)
    k=min(n-2,width)
    if k<1:return result
    adjacency=np.zeros((n,n),dtype=np.float64)
    for a,b in edges:
        adjacency[a,b]=1;adjacency[b,a]=1
    degree=adjacency.sum(axis=1).clip(min=1)
    normalized_adj=adjacency/np.sqrt(degree[:,None]*degree[None,:])
    values,vectors=np.linalg.eigh(normalized_adj)
    selected=vectors[:,np.argsort(values)[-k:][::-1]].copy()
    for column in range(k):
        if selected[np.argmax(np.abs(selected[:,column])),column]<0:selected[:,column]*=-1
    selected/=np.maximum(np.linalg.norm(selected,axis=1,keepdims=True),1e-12)
    result[:,:k]=selected.astype(np.float32)
    return result


def build_tribes(raw,company_ids,hops=2):
    if len(set(company_ids))!=len(company_ids):raise ValueError('Duplicate company order')
    lookup={company_id:i for i,company_id in enumerate(company_ids)}
    if set(lookup)!={x['company_id'] for x in raw['companies']}:
        raise ValueError('Tribe companies differ from the exact baseline cohort')
    canonical=set();record_ids=[]
    for edge in raw['relations']:
        if edge['type']!='investment':continue
        a=lookup[edge['source_company_id']];b=lookup[edge['target_company_id']]
        if a==b:continue
        canonical.add((a,b));record_ids.append(edge.get('record_id'))
    outgoing=defaultdict(set);incoming=defaultdict(set);adj=defaultdict(set)
    for a,b in canonical:
        outgoing[a].add(b);incoming[b].add(a);adj[a].add(b);adj[b].add(a)
    members=[];batch=[];centers=[];edges=[];degrees=[];sp_in=[];sp_out=[];positions=[];sizes=[]
    for root in range(len(company_ids)):
        nodes={root};frontier={root}
        for _ in range(hops):
            nxt={v for u in frontier for v in adj[u]}-nodes
            nodes|=nxt;frontier=nxt
        ordered=[root]+sorted(nodes-{root});local={node:i for i,node in enumerate(ordered)}
        local_edges=sorted((local[a],local[b]) for a in ordered for b in outgoing[a] if b in nodes)
        offset=len(members);centers.append(offset);members.extend(ordered);batch.extend([root]*len(ordered))
        edges.extend((a+offset,b+offset) for a,b in local_edges)
        local_degrees=Counter(b for a,b in local_edges)
        degrees.extend(local_degrees[i] for i in range(len(ordered)))
        din=distances(incoming,root,nodes);dout=distances(outgoing,root,nodes)
        sp_in.extend(din.get(i,-1) for i in ordered);sp_out.extend(dout.get(i,-1) for i in ordered)
        positions.append(spectral_position(len(ordered),local_edges));sizes.append(len(ordered))
    global_edges,global_weights,audit,text_policy=text_links(raw,company_ids)
    arrays=dict(company_ids=np.asarray(company_ids),member_global=np.asarray(members,dtype=np.int64),
        tribe_batch=np.asarray(batch,dtype=np.int64),centers=np.asarray(centers,dtype=np.int64),
        local_edges=np.asarray(edges,dtype=np.int64).reshape(-1,2).T,local_degree=np.asarray(degrees,dtype=np.int64),
        sp_in=np.asarray(sp_in,dtype=np.int64),sp_out=np.asarray(sp_out,dtype=np.int64),
        spectral=np.concatenate(positions),global_edges=global_edges,global_weights=global_weights,
        tribe_sizes=np.asarray(sizes,dtype=np.int64))
    policy=dict(investment_records=len(record_ids),canonical_directed_investment_pairs=len(canonical),
        tribes=len(company_ids),non_singleton_tribes=sum(n>1 for n in sizes),
        total_tribe_nodes=len(members),total_tribe_directed_edges=len(edges),max_tribe_nodes=max(sizes),
        local_neighborhood='two-hop weak investment neighborhood; induced canonical directed investment edges',
        investor_mapping='original corporate investor -> investee; only companies in original 5680 cohort; no invented external entities',
        structural_features='spectral32, directed incoming degree, incoming/outgoing shortest path, root flag; all nodes company type',
        missing_investment='one root company in its singleton tribe; keep every original company',
        labels_used=False,global_text_graph=text_policy)
    return arrays,policy,audit


def graph_content_sha(arrays):
    digest=hashlib.sha256()
    for key in sorted(arrays):
        x=np.ascontiguousarray(arrays[key]);digest.update(key.encode());digest.update(str(x.dtype).encode())
        digest.update(json.dumps(list(x.shape)).encode());digest.update(x.tobytes())
    return digest.hexdigest()
