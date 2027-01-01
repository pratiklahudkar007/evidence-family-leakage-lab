"""Fictional evidence text classification with explicit family leakage diagnostics."""
from dataclasses import dataclass
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, average_precision_score, confusion_matrix, roc_auc_score

SCENARIOS=('stable','new_vocabulary','mixed_vocabulary')
MODES=('row','family')
VIEWS=('raw','content')
STRONG=('variance','exception','unresolved','mismatch')
WEAK=('matched','routine','verified','resolved')
NEW_STRONG=('divergence','deviation','pending','discrepancy')
NEW_WEAK=('aligned','standard','confirmed','closed')
@dataclass(frozen=True)
class Document:
    key:str
    family:str
    label:int
    metadata:tuple[str,...]
    content:tuple[str,...]
def generate(seed,nfamilies=240,docs_per_family=10):
    if nfamilies<12 or docs_per_family<2:raise ValueError('Need families and repeated documents')
    rng=np.random.default_rng(seed);docs=[]
    labels=np.tile([0,1],(nfamilies+1)//2)[:nfamilies];rng.shuffle(labels)
    for i,y in enumerate(labels):
        family=f'F{i:04d}';mark=(f'casefamily_{i:04d}',f'layout_{i:04d}', 'evidence')
        for j in range(docs_per_family):
            words=[]
            for k in range(3):
                positive=int(y) if rng.random()<.69 else 1-int(y)
                words.append(str(rng.choice(STRONG if positive else WEAK)))
            words.extend([str(rng.choice(['attachment','record','summary','review'])),str(rng.choice(['internal','external','intake']))])
            docs.append(Document(f'{family}-{j:02}',family,int(y),mark,tuple(words)))
    return docs
def split(docs,mode,seed):
    if mode not in MODES:raise ValueError('Unknown split')
    if len({x.key for x in docs})!=len(docs):raise ValueError('Duplicate keys')
    if mode=='row':
        tr,te=train_test_split(range(len(docs)),test_size=.30,random_state=seed,stratify=[d.label for d in docs])
        return [docs[i] for i in tr],[docs[i] for i in te]
    groups={}
    for d in docs:
        if d.family in groups and groups[d.family]!=d.label:raise ValueError('Fixture assumes common family label')
        groups[d.family]=d.label
    ids=sorted(groups)
    train,test=train_test_split(ids,test_size=.30,random_state=seed,stratify=[groups[g] for g in ids])
    train=set(train);test=set(test)
    return [d for d in docs if d.family in train],[d for d in docs if d.family in test]
def text(d,view,scenario='stable'):
    if view not in VIEWS or scenario not in SCENARIOS:raise ValueError('Unknown view/scenario')
    mapping=dict(zip(STRONG+WEAK,NEW_STRONG+NEW_WEAK))
    content=d.content
    # New terminology has the same synthetic meaning, but an unseen surface form.
    if scenario=='new_vocabulary' or (scenario=='mixed_vocabulary' and int(d.family[1:])%2==0):
        content=tuple(mapping.get(w,w) for w in content)
    return ' '.join((d.metadata if view=='raw' else ()) + content)
def evaluate(docs,mode,view,scenario,seed,examples=12):
    train,test=split(docs,mode,seed)
    family_train={d.family for d in train};family_test={d.family for d in test}
    overlap=family_train&family_test
    vec=CountVectorizer(binary=True)
    x=vec.fit_transform([text(d,view) for d in train])
    model=LogisticRegression(C=1.0,max_iter=500,random_state=seed).fit(x,[d.label for d in train])
    xt=vec.transform([text(d,view,scenario) for d in test])
    p=model.predict_proba(xt)[:,1];pred=p>=.5;y=np.array([d.label for d in test])
    terms=vec.get_feature_names_out();coeff=model.coef_[0]
    evidence=[]
    # Illustrations use deterministic order, not selected for a desirable outcome.
    for i,d in enumerate(test[:examples]):
        idx=xt[i].indices; pairs=sorted([(str(terms[j]),float(coeff[j])) for j in idx],key=lambda x:(-abs(x[1]),x[0]))
        evidence.append(dict(key=d.key,family=d.family,label=d.label,probability=float(p[i]),predicted=int(pred[i]),seen_family=d.family in family_train,
                             text=text(d,view,scenario),contributions=pairs[:5],intercept=float(model.intercept_[0])))
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(mode=mode,view=view,scenario=scenario,train=len(train),test=len(test),family_train=len(family_train),family_test=len(family_test),overlap=len(overlap),
                seen_test_rows=sum(d.family in family_train for d in test),balanced_accuracy=float(balanced_accuracy_score(y,pred)),ap=float(average_precision_score(y,p)),auc=float(roc_auc_score(y,p)),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),examples=evidence)
def suite(seed,scenario):
    docs=generate(seed)
    return [evaluate(docs,m,v,scenario,seed+901) for m in MODES for v in VIEWS]
def benchmark(repeats=20):
    result={}
    for s in SCENARIOS:
        acc={m+'_'+v:[] for m in MODES for v in VIEWS}
        for seed in range(700,700+repeats):
            for row in suite(seed,s):
                acc[row['mode']+'_'+row['view']].append(row)
        result[s]={k:dict(balanced_accuracy=float(np.mean([x['balanced_accuracy'] for x in a])),ap=float(np.mean([x['ap'] for x in a])),
                         auc=float(np.mean([x['auc'] for x in a])),overlap=float(np.mean([x['overlap'] for x in a])),seen_test_fraction=float(np.mean([x['seen_test_rows']/x['test'] for x in a])),
                         repeats=repeats) for k,a in acc.items()}
    return result
if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))
