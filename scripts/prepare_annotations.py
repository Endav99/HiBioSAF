"""Build candidate-gene annotations from locally downloaded official annotation files.
Input candidate CSV: gene_id,category; use standardized HGNC symbols.
GO GAF column 3 is gene product symbol, column 5 GO ID, column 7 evidence code.
Reactome Ensembl2Reactome_All_Levels.txt maps Ensembl genes to pathways.
HGNC complete set provides symbol and ensembl_gene_id. No patient outcomes are used.
"""
import argparse,gzip
from collections import defaultdict
from pathlib import Path
import pandas as pd
from hibiosaf.data.trees import CATEGORIES

def lines(path):
    with (gzip.open(path,'rt',encoding='utf-8') if str(path).endswith('.gz') else open(path,encoding='utf-8')) as f:
        yield from f

def go_terms(obo):
    terms={};cur={}
    for raw in lines(obo):
        line=raw.strip()
        if line.startswith('['):
            if cur.get('id') and cur.get('name'):terms[cur['id']]=cur['name']
            cur={}
        elif line.startswith('id: GO:'):cur['id']=line[4:]
        elif line.startswith('name: '):cur['name']=line[6:]
    if cur.get('id') and cur.get('name'):terms[cur['id']]=cur['name']
    return terms

def main():
    p=argparse.ArgumentParser();p.add_argument('--candidates',required=True);p.add_argument('--hgnc',required=True);p.add_argument('--go-gaf',required=True);p.add_argument('--go-obo',required=True);p.add_argument('--reactome',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    cand=pd.read_csv(a.candidates,dtype=str,keep_default_na=False);hgnc=pd.read_csv(a.hgnc,sep='\t',dtype=str,keep_default_na=False);symbols=set(hgnc.symbol);aliases=defaultdict(set)
    for r in hgnc.itertuples():
        for field in ('alias_symbol','prev_symbol'):
            for alias in getattr(r,field,'').split('|'):
                if alias:aliases[alias].add(r.symbol)
    def normalize(g):
        g=g.strip()
        if g in symbols:return g
        if len(aliases[g])==1:return next(iter(aliases[g]))
        raise ValueError(f'Unknown or ambiguous HGNC symbol: {g}')
    cand['gene_id']=cand.gene_id.map(normalize);cand=cand.drop_duplicates(['gene_id','category']);wanted=set(cand.gene_id)
    if set(cand.category)!=set(CATEGORIES):raise ValueError('Candidates must cover all six categories')
    ens={r.ensembl_gene_id.split('.')[0]:r.symbol for r in hgnc.itertuples() if r.ensembl_gene_id and r.symbol in wanted};names=go_terms(a.go_obo);go=defaultdict(set);react=defaultdict(set)
    for l in lines(a.go_gaf):
        if l.startswith('!'):continue
        c=l.rstrip('\n').split('\t')
        if len(c)<15 or c[2] not in wanted or 'NOT' in c[3].split('|') or 'taxon:9606' not in c[12].split('|'):continue
        go[c[2]].add(f'{c[4]} {names.get(c[4],"")} [{c[6]}]')
    for l in lines(a.reactome):
        c=l.rstrip('\n').split('\t')
        if len(c)<6 or c[5]!='Homo sapiens':continue
        g=ens.get(c[0].split('.')[0])
        if g:react[g].add(f'{c[1]} {c[3]}')
    cand['go_annotation']=cand.gene_id.map(lambda g:'; '.join(sorted(go[g])));cand['reactome_annotation']=cand.gene_id.map(lambda g:'; '.join(sorted(react[g])))
    missing=cand[(cand.go_annotation=='')&(cand.reactome_annotation=='')]
    if len(missing):raise ValueError(f'No annotations for {len(missing)} gene-category rows; inspect local source coverage')
    cand['source']=cand.gene_id.map(lambda g:'; '.join(x for x in [('https://geneontology.org/ ('+Path(a.go_gaf).name+')') if go[g] else '',('https://reactome.org/ ('+Path(a.reactome).name+')') if react[g] else ''] if x))
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);cand[['gene_id','category','go_annotation','reactome_annotation','source']].to_csv(a.out,index=False)
if __name__=='__main__':main()
