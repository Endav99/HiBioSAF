"""Offline progressive API generation, reviewed by experts before training.
Input annotations are explicitly provided by the user from GO/Reactome; no outcomes.
"""
import json,re,time
from pathlib import Path
import pandas as pd
from .trees import Node,AttributeTree,CATEGORIES,COLUMNS

def generate_trees(cohort,diagnosis,annotations,outdir,model_id):
    from openai import OpenAI
    client=OpenAI();outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    def ask(role,task,validate):
        for attempt in range(3):
            try:
                response=client.responses.create(model=model_id,input=[{'role':'system','content':role+' Return only a JSON object with a nodes array. Do not use patient outcomes. Each node needs name and text.'},{'role':'user','content':task}],text={'format':{'type':'json_object'}})
                rows=json.loads(response.output_text)['nodes']; validate(rows);return rows
            except Exception as e:
                if attempt==2:raise RuntimeError('Generation or validation failed after 3 attempts') from e
                time.sleep(2**attempt)
    def clean(s):return re.sub(r'\s+',' ',str(s)).strip()
    def valid(rows):
        if not isinstance(rows,list) or not rows:raise ValueError('Empty nodes')
        names=[clean(r['name']).casefold() for r in rows]
        if len(set(names))!=len(names) or any(not n or not clean(r['text']) for n,r in zip(names,rows)):raise ValueError('Duplicates or blank text')
    def node(nid,pid,l,r,gene='',source=''):return Node(nid,pid,l,clean(r['name']),clean(r['text']),gene,source,'pending')
    root=Node('r','',1,diagnosis,diagnosis,review_status='pending');pn=[root];gn=[root]
    attrs=ask('Histopathology domain expert',f'{diagnosis}: generate 6–12 distinguishable observable pathological attributes. Each node has name,text.',lambda r:(valid(r),len(r)>=6 or (_ for _ in ()).throw(ValueError('Need at least six attributes'))))
    for k,a in enumerate(attrs,1):
        aid=f'a{k}';pn.append(node(aid,'r',2,a))
        ds=ask('Histopathology domain expert',f'{diagnosis}; parent={json.dumps(a)}. Generate 2–5 specific observable morphological descriptions; no molecular claims.',valid)
        for j,d in enumerate(ds,1):pn.append(node(f'd{k}_{j}',aid,3,d))
    ann=pd.read_csv(annotations,dtype=str,keep_default_na=False)
    needed={'gene_id','category','go_annotation','reactome_annotation','source'}
    if not needed.issubset(ann.columns) or set(ann.category)!=set(CATEGORIES):raise ValueError('Annotation CSV must contain the six categories and required fields')
    if (ann.gene_id=='').any() or (ann.source=='').any() or ann.duplicated(['gene_id','category']).any():raise ValueError('Standardize/deduplicate gene identifiers and annotation sources first')
    for k,cat in enumerate(CATEGORIES,1):
        aid=f'a{k}';gn.append(node(aid,'r',2,dict(name=cat,text=cat)))
        rows=ann[ann.category==cat].to_dict('records');lookup={r['gene_id']:r for r in rows}; buckets={}
        # Batch candidate annotations to keep prompts bounded. Merge attributes by normalized name.
        for start in range(0,len(rows),64):
            block=rows[start:start+64];ids={r['gene_id'] for r in block}
            def check(attrs):
                valid(attrs);assigned=set()
                for a in attrs:
                    genes=a['gene_ids']
                    if not genes or not set(genes)<=ids:raise ValueError('Unknown or empty gene assignment')
                    assigned.update(genes)
                if assigned!=ids:raise ValueError('Incomplete assignment')
            attrs=ask('Molecular biology domain expert',f'{diagnosis}; category={cat}. Group candidate genes into molecular attributes, use only supplied annotations, include gene_ids in each node. Every gene must be assigned. {json.dumps(block)}',check)
            for a in attrs:
                key=clean(a['name']).casefold();b=buckets.setdefault(key,dict(name=clean(a['name']),text=clean(a['text']),gene_ids=set()));b['gene_ids'].update(a['gene_ids'])
        for j,a in enumerate(buckets.values(),1):
            bid=f'b{k}_{j}';gn.append(node(bid,aid,3,a))
            for l,gene in enumerate(sorted(a['gene_ids']),1):
                row=lookup[gene]
                def check_leaf(r):
                    valid(r)
                    if len(r)!=1 or r[0]['name']!=gene:raise ValueError('Gene ID mismatch')
                d=ask('Molecular biology domain expert',f'{diagnosis}; category={cat}; attribute={a["name"]}; gene={json.dumps(row)}. Generate exactly one description, name must be {gene}. Do not invent annotations.',check_leaf)[0]
                gn.append(node(f'd{k}_{j}_{l}',bid,4,d,gene,row['source']))
    for kind,ns,q in [('PAT',pn,'p'),('GAT',gn,'g')]:
        AttributeTree(ns,q,allow_examples=True)
        pd.DataFrame([n.__dict__ for n in ns],columns=COLUMNS).to_csv(outdir/f'{cohort}_{kind}_PENDING_REVIEW.csv',index=False)
        (outdir/f'{cohort}_{kind}_PENDING_REVIEW.json').write_text(json.dumps([n.__dict__ for n in ns],indent=2,ensure_ascii=False),encoding='utf-8')
