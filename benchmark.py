"""Reproducible defensive IDS feasibility benchmark. No network activity is performed."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[v]='1'
import argparse, hashlib, json, pickle, platform, sys, time, threading, tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
import psutil

SEED=42; WINDOW=1000; FEATURES=['duration','pkts','bytes','rate']
MODELS=['Flat-LR','Random Forest','Graph-1hop','Graph-FP32','Graph-INT8']

def synthetic():
    """Artificial numeric fixtures, not captured traffic or real attack implementations."""
    rng=np.random.default_rng(SEED); rows=[]; t=0
    for group in range(240):
        fam=group%10-4; name='benign' if fam<0 else f'synthetic_{fam+1}'
        y=int(fam>=0); shift=0 if not y else .35+.10*fam
        for j in range(30):
            z=rng.normal(size=4)+shift*np.array([1,-.7,.7,1.1])
            v=np.exp(z)*np.array([1,12,800,15]); src=f'host_{group%80}'; dst=f'peer_{(group*7+j%4)%90}'
            rows.append((t,src,dst,*v,y,name)); t+=rng.uniform(.01,.5)
    return pd.DataFrame(rows,columns=['timestamp','src_ip','dst_ip',*FEATURES,'label','family'])

def sort_rows(df): return df.sort_values(['timestamp','row_id'],kind='stable').reset_index(drop=True)

def load(path):
    df=pd.read_csv(path) if path else synthetic()
    columns=['timestamp','src_ip','dst_ip',*FEATURES,'label','family']; required=set(columns)
    if not required.issubset(df): raise ValueError(f'Missing columns: {required-set(df)}')
    df=df[columns].copy()
    for col in ['timestamp','label',*FEATURES]: df[col]=pd.to_numeric(df[col],errors='coerce')
    df=df.replace([np.inf,-np.inf],np.nan).dropna().drop_duplicates().reset_index(drop=True)
    if not df.label.isin([0,1]).all(): raise ValueError('Labels must be 0/1')
    df['family']=np.where(df.label.eq(0),'benign',df.family.astype(str))
    if (df.label.eq(1)&df.family.eq('benign')).any(): raise ValueError('Invalid family')
    df['row_id']=np.arange(len(df)); return sort_rows(df)

def splits(df):
    benign=sort_rows(df[df.label.eq(0)]); cut=int(.6*len(benign)); assert 0<cut<len(benign)
    families=sorted(df.loc[df.label.eq(1),'family'].unique()); assert len(families)>=2
    for family in families:
        tr=sort_rows(pd.concat([benign.iloc[:cut],df[df.label.eq(1)&df.family.ne(family)]]))
        te=sort_rows(pd.concat([benign.iloc[cut:],df[df.label.eq(1)&df.family.eq(family)]]))
        assert not set(tr.row_id)&set(te.row_id) and family not in set(tr.family)
        yield family,tr,te

def adjacency(df):
    """Undirected consecutive endpoint links inside a sorted block; same row order as X."""
    n=len(df); links=set((i,i) for i in range(n)); last={}
    for i,(src,dst) in enumerate(zip(df.src_ip,df.dst_ip)):
        for host in {src,dst}:
            if host in last: j=last[host]; links.add((i,j)); links.add((j,i))
            last[host]=i
    r,c=zip(*sorted(links)); a=sparse.csr_matrix((np.ones(len(r),dtype=np.float32),(r,c)),shape=(n,n)); d=np.asarray(a.sum(axis=1)).ravel()**(-.5)
    return (sparse.diags(d)@a@sparse.diags(d)).tocsr()

def prepare_graph(df): return [adjacency(df.iloc[i:i+WINDOW]) for i in range(0,len(df),WINDOW)]
def propagate(x,graphs,hops):
    out=[]; start=0
    for a in graphs:
        h=x[start:start+a.shape[0]]
        for _ in range(hops): h=a@h
        out.append(h); start+=a.shape[0]
    assert start==len(x); return np.concatenate(out).astype(np.float32)
def scale(a): return float(max(float(np.max(np.abs(a)))/127,1e-12))
def quant(a,s): return np.clip(np.rint(a/s),-127,127).astype(np.int8)

def fit_models(tr):
    scaler=StandardScaler().fit(tr[FEATURES]); x=scaler.transform(tr[FEATURES]).astype(np.float32); y=tr.label.to_numpy(); graphs=prepare_graph(tr)
    h1=propagate(x,graphs,1); h2=propagate(x,graphs,2)
    models={}
    for name,features,hops in [('Flat-LR',x,0),('Graph-1hop',h1,1),('Graph-FP32',h2,2)]:
        lr=LogisticRegression(C=1,solver='lbfgs',max_iter=1000,random_state=SEED).fit(features,y)
        models[name]={'scaler':scaler,'hops':hops,'w':lr.coef_.ravel().astype(np.float32),'b':np.float32(lr.intercept_[0])}
    rf=RandomForestClassifier(n_estimators=50,max_depth=10,min_samples_leaf=2,n_jobs=1,random_state=SEED).fit(x,y)
    models['Random Forest']={'scaler':scaler,'hops':0,'rf':rf}
    f=models['Graph-FP32']; sw=scale(f['w']); sx=scale(h2)
    models['Graph-INT8']={'scaler':scaler,'hops':2,'qw':quant(f['w'],sw),'sw':np.float32(sw),'sx':np.float32(sx),'b':f['b']}
    return models

def predict(model,df):
    start=time.perf_counter_ns(); x=model['scaler'].transform(df[FEATURES]).astype(np.float32); t1=time.perf_counter_ns()
    g=prepare_graph(df) if model['hops'] else None; t2=time.perf_counter_ns()
    h=propagate(x,g,model['hops']) if g is not None else x; t3=time.perf_counter_ns()
    if 'rf' in model: y=model['rf'].predict(h)
    elif 'qw' in model:
        q=quant(h,model['sx']); acc=q.astype(np.int32)@model['qw'].astype(np.int32); logits=acc.astype(np.float32)*model['sx']*model['sw']+model['b']; y=(logits>=0).astype(int)
    else: y=(h@model['w']+model['b']>=0).astype(int)
    t4=time.perf_counter_ns(); ms=np.diff([start,t1,t2,t3,t4])/1e6
    return y,dict(zip(['preprocess_ms','graph_ms','propagation_ms','head_ms','total_ms'],[*ms,ms.sum()]))

def storage(model):
    w=model.get('qw',model.get('w')); raw=int(w.nbytes) if w is not None else None
    head=(raw+4+8 if 'qw' in model else raw+4) if raw is not None else None
    return raw,head,len(pickle.dumps(model,protocol=4))

def memory(model,df):
    p=psutil.Process(); base=p.memory_info().rss; samples=[base]; stop=threading.Event()
    def sample():
        while not stop.wait(.001): samples.append(p.memory_info().rss)
    thread=threading.Thread(target=sample); thread.start()
    try: predict(model,df); samples.append(p.memory_info().rss)
    finally: stop.set(); thread.join()
    tracemalloc.start(); predict(model,df); _,heap=tracemalloc.get_traced_memory(); tracemalloc.stop()
    return base,max(samples),heap

def metrics(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return {'f1':f1_score(y,p,zero_division=0),'macro_f1':f1_score(y,p,average='macro',zero_division=0),'precision':precision_score(y,p,zero_division=0),'recall':recall_score(y,p,zero_division=0),'fpr':fp/(fp+tn),'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def run(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); df=load(args.csv)
    counts=df.groupby(['family','label']).size().rename('flows').reset_index(); counts.to_csv(out/'dataset_counts.csv',index=False)
    rows=[]; timing=[]; predictions=[]; rng=np.random.default_rng(SEED)
    for family,tr,te in splits(df):
        print('Fold:',family,'train',len(tr),'test',len(te),flush=True); models=fit_models(tr)
        for name in MODELS:
            model=models[name]; pred,_=predict(model,te); raw,head,serialized=storage(model); base,peak,heap=memory(model,te)
            rows.append({'family':family,'model':name,'train_benign':int(tr.label.eq(0).sum()),'train_attack':int(tr.label.eq(1).sum()),'test_benign':int(te.label.eq(0).sum()),'test_attack':int(te.label.eq(1).sum()),'weight_bytes':raw,'head_bytes':head,'serialized_bytes':serialized,'rss_baseline_bytes':base,'rss_sampled_peak_bytes':peak,'python_heap_peak_bytes':heap,**metrics(te.label,pred)})
            predictions.extend(zip([family]*len(te),[name]*len(te),te.row_id,te.label,pred))
        for rep in range(-args.warmup,args.repeats):
            for name in rng.permutation(MODELS):
                _,times=predict(models[name],te)
                if rep>=0: timing.append({'family':family,'model':name,'repeat':rep,'batch_flows':len(te),**times})
    pd.DataFrame(rows).to_csv(out/'per_fold.csv',index=False); pd.DataFrame(timing).to_csv(out/'timing_raw.csv',index=False)
    pd.DataFrame(predictions,columns=['family','model','row_id','label','prediction']).to_csv(out/'predictions.csv',index=False)
    env={'data':'user-supplied normalized CSV' if args.csv else 'synthetic fixture; not BoT-IoT','data_sha256':hashlib.sha256(df.to_csv(index=False).encode()).hexdigest(),'seed':SEED,'window':WINDOW,'warmup':args.warmup,'repeats':args.repeats,'python':sys.version,'platform':platform.platform(),'cpu':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor(),'logical_cpus':os.cpu_count(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'psutil':psutil.__version__,'benchmark_scope':'in-memory sorted flow table to predictions; excludes input capture, disk I/O, sorting, batch collection and training'}
    for name in ['cpu.max','memory.max']:
        p=Path('/sys/fs/cgroup')/name
        if p.exists(): env[name]=p.read_text().strip()
    (out/'environment.json').write_text(json.dumps(env,indent=2)); print('Saved',out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--csv'); p.add_argument('--out',default='results/synthetic'); p.add_argument('--warmup',type=int,default=3); p.add_argument('--repeats',type=int,default=30); args=p.parse_args(); assert args.repeats>0 and args.warmup>=0; run(args)
