# -*- coding: utf-8 -*-
"""Post-hoc paired analysis of JIA02b predictions. No training or tuning.
Python 3.9+, numpy, pandas. Accepts directories or ZIP archives.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BNAME='JIA02b_Strict_Original_Framework_Ablation_Results'
ENAME='JIA04_Agricultural_Environment_Analysis_Results'
ONAME='JIA02c_Phenology_Physics_Interaction_Statistics_Results'
FULL={'PH':'S0_Ref_H8e','PP':'PP_SRL_Full'}
KEY=['sample_key','year','fips','state_alpha']
VARIANTS=['NoAPAR','NoLocalShift','NoLocalShift_NoAPAR','FixedCalendarAddedBlock','NoLocalTimingFeatures','NoHierarchy']
ENV=['AbsPeakOffset','LocalSupport','VPD_-90_45','RootzoneWetness_-90_45','State']

def read(src,name):
    if src.is_dir(): b=(src/name).read_bytes()
    else:
        with zipfile.ZipFile(src) as z:
            hits=[n for n in z.namelist() if n.split('/')[-1]==name]
            if len(hits)!=1: raise ValueError(f'{name}: expected one archive member, got {hits}')
            b=z.read(hits[0])
    return pd.read_csv(io.BytesIO(b),dtype={'fips':str,'sample_key':str}),hashlib.sha256(b).hexdigest()

def holm(p):
    p=np.asarray(p,float); out=np.full(len(p),np.nan); idx=np.flatnonzero(np.isfinite(p)); idx=idx[np.argsort(p[idx])]
    out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(idx),0,-1))) if len(idx) else []
    return out

def bootstrap(e, labels, nboot, seed):
    # e contains squared errors, one column per model. Same block draw for all models.
    _,idx=np.unique(labels,return_inverse=True); k=int(idx.max()+1)
    counts=np.bincount(idx); sums=np.zeros((k,e.shape[1])); np.add.at(sums,idx,e)
    rng=np.random.default_rng(seed); out=[]
    for start in range(0,nboot,512):
        w=rng.multinomial(k,np.full(k,1/k),size=min(512,nboot-start))
        out.append((w@sums)/(w@counts)[:,None])
    return np.vstack(out),k

def stats(point,draw):
    lo,hi=np.quantile(draw,[.025,.975]); n=len(draw)
    # Approximate two-sided centered bootstrap test, not a randomization test.
    p=(1+np.count_nonzero(np.abs(draw-point)>=abs(point)))/(n+1)
    return dict(Estimate=point,CI025=lo,CI975=hi,P_centered=p)

def effects(m,ix,fam):
    f=m[...,ix[FULL[fam]]]; a=m[...,ix[fam+'_NoAPAR']]; s=m[...,ix[fam+'_NoLocalShift']]; b=m[...,ix[fam+'_NoLocalShift_NoAPAR']]
    return {'APAR_with_shift':a-f,'APAR_without_shift':b-s,'Shift_with_APAR':s-f,'Shift_without_APAR':b-a,'Interaction':s-f-b+a}

def audit_keys(d):
    d['fips']=d.fips.str.zfill(5); d['year']=d.year.astype(int)
    if d.sample_key.duplicated().any() or d[KEY].isna().any().any(): raise ValueError('Duplicate or missing keys')
    if not (d.sample_key==d.year.astype(str)+'_'+d.fips).all(): raise ValueError('Inconsistent sample_key')
    return d

def save(d,out,name):
    d.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')


def main():
    ap=argparse.ArgumentParser(description=__doc__); root=Path(__file__).resolve().parent.parent/'results'
    ap.add_argument('--root',type=Path,default=root); ap.add_argument('--ablation',type=Path); ap.add_argument('--environment',type=Path); ap.add_argument('--out',type=Path); ap.add_argument('--nboot',type=int,default=20000); ap.add_argument('--seed',type=int,default=20261221); ap.add_argument('--skip-environment',action='store_true'); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test:
        assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06]); x=np.array([[1.,4.],[1.,4.],[1.,4.]]) ; b,k=bootstrap(x,[1,1,2],100,1); assert k==2 and np.allclose(b,x[0]); print('Self-test passed'); return
    if a.nboot<1000: ap.error('--nboot must be >=1000')
    src=a.ablation or a.root/BNAME; env=a.environment or a.root/ENAME; out=a.out or a.root/ONAME; out.mkdir(parents=True,exist_ok=True)
    hashes={}; d,h=read(src,'JIA02b_Predictions_AllModels.csv'); hashes['predictions']=h; d=audit_keys(d).sort_values('sample_key').reset_index(drop=True)
    if (len(d),d.fips.nunique(),sorted(d.year.unique()))!=(1112,218,list(range(2017,2024))): raise ValueError('Unexpected cohort')
    cols=list(FULL.values())+['Fixed_ChampionFamily','Prior_EB']+[f+'_'+v for f in FULL for v in VARIANTS]+['PP_NoMixed']; ix={c:i for i,c in enumerate(cols)}
    y=d.yield_t_ha.to_numpy(float); pred=d[cols].to_numpy(float)
    if not np.isfinite(y).all() or not np.isfinite(pred).all(): raise ValueError('Nonfinite yield/predictions')
    e=(pred-y[:,None])**2; m=e.mean(0); rm=np.sqrt(m); cr=[]; ir=[]; conditional=[]; annual=[]; annual_ablation=[]; leave=[]; sample=d[KEY].copy()
    for f in FULL:
        for name,val in effects(e,ix,f).items(): sample[f+'_'+name]=val
        for yr in sorted(d.year.unique()):
            mask=d.year.to_numpy()==yr
            for v in VARIANTS+(['NoMixed'] if f=='PP' else []):
                rr=np.sqrt(e[mask].mean(0)); annual_ablation.append(dict(Family=f,Year=yr,Variant=v,N=int(mask.sum()),Gain_RMSE=rr[ix[f+'_'+v]]-rr[ix[FULL[f]]]))
            for name,val in effects(e[mask].mean(0),ix,f).items(): annual.append(dict(Family=f,Year=yr,Effect=name,MSE=val,RMSE=effects(np.sqrt(e[mask].mean(0)),ix,f)[name],N=int(mask.sum())))
            for name,val in effects(e[~mask].mean(0),ix,f).items(): leave.append(dict(Family=f,ExcludedYear=yr,Effect=name,MSE=val,RMSE=effects(np.sqrt(e[~mask].mean(0)),ix,f)[name],N=int((~mask).sum())))
    for block,key in [('County','fips'),('Year','year')]:
        b,k=bootstrap(e,d[key],a.nboot,a.seed+(block=='Year')); r=np.sqrt(b)
        for f,full in FULL.items():
            for v in VARIANTS+(['NoMixed'] if f=='PP' else []):
                j,i=ix[f+'_'+v],ix[full]; cr.append(dict(Block=block,Family=f,Variant=v,Model=f+'_'+v,Reference=full,NBlocks=k,**stats(rm[j]-rm[i],r[:,j]-r[:,i])))
            for scale,point,draw in [('MSE',m,b),('RMSE',rm,r)]:
                for name,val in effects(point,ix,f).items():
                    row=dict(Block=block,Family=f,Scale=scale,Effect=name,NBlocks=k,**stats(val,effects(draw,ix,f)[name])); (ir if name=='Interaction' else conditional).append(row)
    cr=pd.DataFrame(cr); ir=pd.DataFrame(ir); conditional=pd.DataFrame(conditional)
    cr['P_Holm']=cr.groupby('Block').P_centered.transform(holm)
    # MSE interaction is primary; RMSE interaction is descriptive. Conditional effects separate exploratory family.
    ir['P_Holm']=np.nan; mask=ir.Scale=='MSE'; ir.loc[mask,'P_Holm']=ir[mask].groupby('Block').P_centered.transform(holm)
    conditional['P_Holm']=np.nan; mask=conditional.Scale=='MSE'; conditional.loc[mask,'P_Holm']=conditional[mask].groupby('Block').P_centered.transform(holm)
    old,h=read(src,'JIA02b_Paired_Contrasts.csv'); hashes['archived_contrasts']=h
    audit=old.merge(cr,on=['Block','Model','Reference'],how='left',suffixes=('_old','_new'),validate='one_to_one'); audit['RecomputedMinusArchived']=audit.Estimate-audit.Delta_RMSE; audit['PointMatch']=np.abs(audit.RecomputedMinusArchived)<1e-9
    if not audit.loc[audit.Estimate.notna(),'PointMatch'].all() or audit.Estimate.notna().sum()!=len(cr): raise ValueError('Archived contrast point mismatch')
    for name,table in [('01_Ablation_Contrasts',cr),('02_Interaction',ir),('03_Conditional_Effects',conditional),('04_Annual_Effects',pd.DataFrame(annual)),('05_LeaveYearOut_Sensitivity',pd.DataFrame(leave)),('06_Sample_Effects',sample),('07_Archived_Contrast_Audit',audit),('09_Annual_Ablation',pd.DataFrame(annual_ablation))]: save(table,out,'JIA02c_'+name)
    # Existing JIA04 group labels are reused without optimizing thresholds. Exploratory subgroup estimates.
    if not a.skip_environment:
        g,h=read(env,'JIA04_03_Group_Assignments.csv'); hashes['environment_groups']=h; g=audit_keys(g)
        if set(g.sample_key)!=set(d.sample_key): raise ValueError('Environment cohort mismatch')
        g=d[KEY].merge(g,on=KEY,how='left',validate='one_to_one',indicator=True)
        if not g._merge.eq('both').all(): raise ValueError('Environment key mismatch')
        rows=[]
        for var in ENV:
            for label in sorted(g[var].dropna().unique()):
                mask=g[var].eq(label).to_numpy(); sub=e[mask]; nn=int(mask.sum())
                for block,key in [('County','fips'),('Year','year')]:
                    k=d.loc[mask,key].nunique(); eligible=nn>=30 and k>=5
                    bb=bootstrap(sub,d.loc[mask,key],a.nboot,a.seed+(block=='Year'))[0] if eligible else None
                    for f in FULL:
                        for name in ['Interaction','Shift_with_APAR','APAR_with_shift']:
                            point=effects(sub.mean(0),ix,f)[name]; row=stats(point,effects(bb,ix,f)[name]) if eligible else dict(Estimate=point,CI025=np.nan,CI975=np.nan,P_centered=np.nan)
                            rows.append(dict(Variable=var,Group=label,Block=block,Family=f,Effect=name,N=nn,NBlocks=k,Eligible=eligible,**row))
        sub=pd.DataFrame(rows); sub['P_Holm_exploratory']=sub.groupby('Block').P_centered.transform(holm); save(sub,out,'JIA02c_08_Environmental_Strata')
    manifest=dict(n=len(d),counties=d.fips.nunique(),years=sorted(d.year.unique().tolist()),nboot=a.nboot,seed=a.seed,hashes=hashes,environment=not a.skip_environment,plots=False,primary='MSE interaction; Holm across PH and PP separately by block',ablation_holm='13 module contrasts per block; excludes baseline comparisons',p_method='centered two-sided bootstrap with +1 correction',limitations=['Post-hoc fixed OOF predictions; no retraining','County and year bootstrap separate; not joint dependence correction','Only seven years; approximate inference','Subgroup analyses exploratory; within-group tests do not establish between-group differences','Local shift removal retains explicit timing features and upstream phenology','Leave-year-out sensitivity excludes evaluation records, not model retraining'])
    (out/'Run_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(ir.to_string(index=False)); print('Finished:',out)
if __name__=='__main__': main()
