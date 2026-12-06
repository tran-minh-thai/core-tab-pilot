"""Compare this repository's W-Araucana code, and the group notebook it was lifted from, with the
released AraucanaXAI code (SOURCES.txt): verbatim lines, 8-grams of tokens without comments and
docstrings, and 8-grams of code shape (identifiers, numbers and strings replaced by one symbol).
Baselines: two unrelated modules of this repository. Control: AraucanaXAI utils.py with every
identifier renamed must reach shape 1.0.

    python compare_with_araucanaxai.py <folder with the downloaded sources> <folder holding WeightedAraucana/>
"""
import io, json, keyword, os, re, sys, tokenize, glob
D=sys.argv[1]; R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P=sys.argv[2]
def code_of(path):
    if path.endswith('.ipynb'):
        nb=json.load(open(path)); cells=[]
        for c in nb['cells']:
            if c['cell_type']!='code': continue
            s="".join(c['source']); s="\n".join(l for l in s.split('\n') if not l.lstrip().startswith(('!','%')))
            cells.append(s)
        return "\n".join(cells)
    return open(path,encoding='utf-8',errors='ignore').read()
def toks(src):
    out=[]
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type in (tokenize.COMMENT,tokenize.NL,tokenize.NEWLINE,tokenize.INDENT,tokenize.DEDENT,tokenize.ENDMARKER): continue
            if t.type==tokenize.STRING and (t.string.startswith(('"""',"'''"))): continue   # docstrings
            out.append((t.type,t.string))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # notebooks cells may not join cleanly; tokenize cell-wise fallback
        pass
    return out
def toks_robust(src):
    t=toks(src)
    if t: return t
    out=[]
    for cell in src.split('\n\n'):
        out+=toks(cell)
    return out
def shape(ts): return [('N' if (ty==tokenize.NAME and not keyword.iskeyword(s)) else '0' if ty==tokenize.NUMBER else 'S' if ty==tokenize.STRING else s) for ty,s in ts]
def grams(seq,n=8): return {tuple(seq[i:i+n]) for i in range(len(seq)-n+1)}
def lines(src):
    src=re.sub(r'"""[\s\S]*?"""','',src); return [l.split('#')[0].strip() for l in src.split('\n') if l.split('#')[0].strip()]
TRIVIAL=re.compile(r'^(import |from \S+ import|return\b|else:|try:|except|pass$|break$|continue$|\)|\]|\})')
def compare(tsrc, ref):
    a,b=toks_robust(tsrc),toks_robust(ref)
    ga,gb=grams([s for _,s in a]),grams([s for _,s in b]); sa,sb=grams(shape(a)),grams(shape(b))
    la=lines(tsrc); lb=set(lines(ref))
    nontriv=[l for l in la if not TRIVIAL.match(l)]
    return {'lines':len(la),'lines_eq':sum(l in lb for l in la),'nontrivial':len(nontriv),'nontrivial_eq':sum(l in lb for l in nontriv),
            'eq_lines':[l for l in nontriv if l in lb],
            'ngram':len(ga&gb)/max(1,len(ga)),'shape':len(sa&sb)/max(1,len(sa))}
refs=sorted(p for p in glob.glob(D+'/**/*',recursive=True) if p.endswith(('.py','.ipynb')) and '/.git/' not in p and '/build/' not in p)
ref_all="\n\n".join(code_of(p) for p in refs)
targets={'src/waraucana_orig.py':code_of(R+'/src/waraucana_orig.py'),'src/surrogate.py':code_of(R+'/src/surrogate.py'),
         'notebook Weighted_Araucana_Experiments':code_of(P+'/WeightedAraucana/Weighted_Araucana_Experiments.ipynb'),
         'BASELINE src/context.py':code_of(R+'/src/context.py'),'BASELINE src/metrics.py':code_of(R+'/src/metrics.py')}
# control: AraucanaXAI utils.py with every identifier renamed
u=code_of(D+'/pypi/whl/araucanaxai/utils.py'); names=sorted({s for ty,s in toks(u) if ty==tokenize.NAME and not keyword.iskeyword(s)},key=len,reverse=True)
ren=u
for i,nm in enumerate(names): ren=re.sub(r'\b%s\b'%re.escape(nm),'zz%d'%i,ren)
print('refs:',len(refs),'files'); print('CONTROL renamed utils.py vs refs:',{k:v for k,v in compare(ren,ref_all).items() if k!='eq_lines'})
for name,src in targets.items():
    r=compare(src,ref_all); per={p.split('araucana_src/')[1]:round(compare(src,code_of(p))['shape'],3) for p in refs}
    top=sorted(per.items(),key=lambda x:-x[1])[:3]
    print(f"\n{name}: lines {r['lines_eq']}/{r['lines']}, non-trivial {r['nontrivial_eq']}/{r['nontrivial']}, 8-gram {r['ngram']:.3f}, shape {r['shape']:.3f}; top files by shape {top}")
    for l in r['eq_lines'][:40]: print('   =',l)
