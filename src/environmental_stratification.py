# -*- coding: utf-8 -*-
"""JIA04: exploratory paired environmental diagnostics of frozen JIA02 LOYO predictions.
No fitting of yield models. Run beside E3.10 and JIA02. Python 3.10+.
"""
import argparse, hashlib, importlib.util, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
MODELS=['A0','A1','B0','B1','C0','C1','L0','L1','Ridge_BaseFeatures','Ridge_FullPhysical','S0_Ref_H8e','Fixed_ChampionFamily','Prior_EB']
PAIRS=[('B0','A0'),('B1','A1'),('C0','B0'),('C1','B1'),('L0','B0'),('L1','B1'),('C1','A0'),('L0','A0')]+[(s+'1',s+'0') for s in 'ABCL']+[('S0_Ref_H8e','Fixed_ChampionFamily'),('S0_Ref_H8e','Ridge_FullPhysical'),('Ridge_FullPhysical','Ridge_BaseFeatures')]
# Positive gain means lower error. Difference of gains on squared-error scale.
INTERACTIONS=[('Physics_x_state_vs_calendar','B1','B0','A1','A0'),('Physics_x_dual_vs_state','C1','C0','B1','B0'),('Physics_x_local_vs_state','L1','L0','B1','B0')]
WINDOWS=[(-90,45),(-90,-45),(-45,-15),(-15,10),(10,45)]

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read(path):
    d=pd.read_csv(path,dtype={'sample_key':str,'fips':str}); d['fips']=d.fips.str.zfill(5)
    require(not d.sample_key.duplicated().any(),f'Duplicate keys: {path}')
    require((d.year.astype(str)+'_'+d.fips).equals(d.sample_key),f'Invalid keys: {path}')
    return d

def align(a,b):
    require(set(a.sample_key)==set(b.sample_key),'Sample key sets differ')
    b=b.set_index('sample_key').loc[a.sample_key].reset_index()
    for c in ['year','fips','state_alpha']:
        require(np.array_equal(a[c],b[c]),f'Key metadata mismatch: {c}')
    return b

def source(path):
    spec=importlib.util.spec_from_file_location('original_e310',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def env_features(m,cal,t):
    x=cal['X_seq_raw']; names=list(cal['seq_names']); days=cal['X_eligible_days'].astype(float)
    variables={'RootzoneSM':('CLIM_sm_rootzone_mean','mean'),'RootzoneWetness':('CLIM_sm_rootzone_wetness_mean','mean'),'VPD':('CLIM_vpd_mean_kpa_mean','mean'),'Tmean':('CLIM_tmean_c_mean','mean'),'Tmax':('CLIM_tmax_c_max','mean'),'PrecipRate':('CLIM_precip_mm_sum','rate'),'RadiationRate':('CLIM_solar_radiation_mj_m2_sum','rate')}
    out={}; cov={}
    for lo,hi in WINDOWS:
        mask=(days>0)&(t>=lo)&(t<hi); tag=f'{lo}_{hi}'
        for name,(raw,mode) in variables.items():
            v=x[:,names.index(raw)].astype(float); r,c=m.window_stat(v,mask,days,mode)
            out[f'{name}_{tag}']=r; cov[f'{name}_{tag}']=c
    prod,_=m.productivity(cal,t,np.zeros(len(x)))
    for lo,hi in WINDOWS:
        for name in ['APAR','APAR_TWV']:
            tag=f'state_{lo}_{hi}_{name}'; key=f'{name}_{lo}_{hi}'
            out[key]=prod[tag+'_per_observed_day']; cov[key]=prod[tag+'_coverage']
    return pd.DataFrame(out),pd.DataFrame(cov)

def tertiles(v,years,name):
    # Outer-training-year thresholds; no yield used. Ties may produce empty groups.
    v=np.asarray(v,float); labels=np.full(len(v),'Missing',object); audit=[]
    for yr in np.unique(years):
        tr=v[(years!=yr)&np.isfinite(v)]; te=(years==yr)&np.isfinite(v)
        if len(tr)<3: continue
        a,b=np.quantile(tr,[1/3,2/3]); labels[te]=np.where(v[te]<=a,'Low',np.where(v[te]<=b,'Middle','High'))
        audit.append(dict(Variable=name,TestYear=int(yr),Q33=a,Q67=b,NTrain=len(tr),Tied=bool(a==b)))
    return labels,audit

def groups(d,env,ph):
    years=d.year.to_numpy(); g={'All':np.repeat('All',len(d)),'State':d.state_alpha.to_numpy(),'Year':years.astype(str),'StateYear':(d.state_alpha+'_'+d.year.astype(str)).to_numpy()}; audit=[]
    valid=ph.local_shift_supported.to_numpy()==1; raw=ph.canopy_peak_proxy_median.to_numpy(float); shift=ph.local_shift_days.to_numpy(float)
    require(np.isfinite(raw[valid]).all() and np.isfinite(shift).all(),'Invalid supported shifts')
    g['LocalSupport']=np.where(valid,'Supported','Fallback')
    g['AbsPeakOffset']=np.where(~valid,'Unsupported',np.where(abs(raw)<=5,'0-5d',np.where(abs(raw)<=10,'5-10d','>10d')))
    g['SignedPeakOffset']=np.where(~valid,'Unsupported',np.where(raw< -5,'Early',np.where(raw>5,'Late','Within5d')))
    g['AppliedShiftClipped']=np.where(~valid,'Unsupported',np.where(abs(raw)>20,'Clipped','NotClipped'))
    for name in env:
        g[name],a=tertiles(env[name],years,name); audit.extend(a)
    for name in ['RootzoneWetness_-90_45','VPD_-90_45','RootzoneWetness_-15_10','VPD_-15_10']:
        g['AbsPeakOffset_x_'+name]=np.array([f'{a}|{b}' for a,b in zip(g['AbsPeakOffset'],g[name])])
    return g,pd.DataFrame(audit)

def bootstrap(d,idx,loss,ref,block,nboot,rng,minblocks):
    # Cluster resampling conditional on frozen OOF; not a retraining uncertainty estimate.
    ids=d.iloc[idx][block].to_numpy(); _,inv=np.unique(ids,return_inverse=True); k=inv.max()+1
    if k<minblocks: return k,np.nan,np.nan,np.nan,np.nan
    n=np.bincount(inv); a=np.bincount(inv,weights=loss); b=np.bincount(inv,weights=ref)
    c=rng.multinomial(k,np.full(k,1/k),size=nboot); den=c@n
    gain=(c@b-c@a)/den
    rmse=np.sqrt(c@b/den)-np.sqrt(c@a/den) if (a>=0).all() and (b>=0).all() else np.full(nboot,np.nan)
    lo,hi=np.quantile(gain,[.025,.975]); rl,rh=np.quantile(rmse,[.025,.975])
    return k,lo,hi,rl,rh

def analyze(d,g,nboot,min_n,minblocks):
    y=d.yield_t_ha.to_numpy(float); errors={m:d[m].to_numpy(float)-y for m in MODELS}; sq={m:e**2 for m,e in errors.items()}; metrics=[]; pairs=[]; interactions=[]; rng=np.random.default_rng(2084)
    for var,labels in g.items():
        for label in sorted(set(labels)):
            idx=np.flatnonzero(labels==label); n=len(idx); yy=y[idx]; sst=((yy-yy.mean())**2).sum(); nc=d.iloc[idx].fips.nunique(); ny=d.iloc[idx].year.nunique(); meta=dict(Variable=var,Group=label,N=n,NCounty=nc,NYear=ny,SmallSample=n<min_n)
            for model in MODELS:
                e=errors[model][idx]; metrics.append(dict(**meta,Model=model,RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),Bias=e.mean(),R2=1-np.sum(e**2)/sst if n>=2 and sst>0 else np.nan))
            for model,ref in PAIRS:
                a,b=sq[model][idx],sq[ref][idx]; row=dict(**meta,Model=model,Reference=ref,Gain_MSE=np.mean(b-a),Gain_RMSE=np.sqrt(b.mean())-np.sqrt(a.mean()),Gain_MAE=np.mean(abs(errors[ref][idx])-abs(errors[model][idx])),FractionImproved=np.mean(a<b))
                for block in ['fips','year']:
                    k,lo,hi,rl,rh=bootstrap(d,idx,a,b,block,nboot,rng,minblocks) if n>=min_n else (0,np.nan,np.nan,np.nan,np.nan)
                    row.update({f'{block}_MSE_L95':lo,f'{block}_MSE_U95':hi,f'{block}_RMSE_L95':rl,f'{block}_RMSE_U95':rh})
                pairs.append(row)
            for name,a,b,c,e in INTERACTIONS:
                z=(sq[b]-sq[a]-sq[e]+sq[c])[idx]; row=dict(**meta,Interaction=name,GainDifference_MSE=z.mean())
                for block in ['fips','year']:
                    # Nonnegative split preserves signed contrast without inventing RMSE interaction.
                    _,lo,hi,_,_=bootstrap(d,idx,np.maximum(-z,0),np.maximum(z,0),block,nboot,rng,minblocks) if n>=min_n else (0,np.nan,np.nan,np.nan,np.nan)
                    row.update({f'{block}_L95':lo,f'{block}_U95':hi})
                interactions.append(row)
    return pd.DataFrame(metrics),pd.DataFrame(pairs),pd.DataFrame(interactions)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=HERE.parent/'results'); ap.add_argument('--jia02',type=Path); ap.add_argument('--source',type=Path,default=HERE/'spatiotemporal_residual.py'); ap.add_argument('--bootstrap',type=int,default=5000); ap.add_argument('--min-n',type=int,default=30); ap.add_argument('--min-blocks',type=int,default=5); ap.add_argument('--smoke',action='store_true'); a=ap.parse_args()
    require(a.bootstrap>=100 and a.min_n>=2 and a.min_blocks>=2,'Invalid analysis settings')
    from threadpoolctl import threadpool_limits
    j=a.jia02 or a.root/'JIA02_Phenology_Physics_Ablation_Results'; ar=a.root/'E3_3a_Enhanced_Physical_Tensor_Results'; out=a.root/'JIA04_Agricultural_Environment_Analysis_Results'; out=out/'SMOKE_NOT_FOR_PAPER' if a.smoke else out
    paths={'predictions':j/'E3_10_Predictions_AllModels.csv','phenology':j/'JIA02_Phenology_Proxies.csv','manifest':j/'Run_manifest.json','calendar':ar/'E3_3a_calendar_Tensor.npz','anchors':ar/'01_State_Phenology_Anchors.csv','source':a.source}
    for k,p in paths.items(): require(p.is_file(),f'Missing {k}: {p}')
    manifest=json.loads(paths['manifest'].read_text(encoding='utf-8')); require(manifest['status']=='COMPLETE','JIA02 must be a completed formal run'); require(manifest['source_sha256']==sha(a.source),'E3.10 source hash differs from JIA02')
    d=read(paths['predictions']); require(len(d)==1112 and d.fips.nunique()==218 and list(d.groupby('year').size())==[157,142,145,184,171,179,134] and sorted(d.year.unique())==list(range(2017,2024)),'Unexpected formal sample'); require(np.isfinite(d[MODELS+['yield_t_ha']].to_numpy(float)).all(),'Nonfinite predictions')
    ph=align(d,read(paths['phenology'])); m=source(a.source)
    out.mkdir(parents=True,exist_ok=True); mf=out/'Run_manifest.json'; mf.write_text(json.dumps({'status':'RUNNING'}))
    with threadpool_limits(limits=1):
        cal=m.load_calendar(paths['calendar'],d); t=m.heading_offsets(cal,d,ar); env,cov=env_features(m,cal,t); g,thresholds=groups(d,env,ph)
        if a.smoke: g={k:g[k] for k in ['All','LocalSupport','AbsPeakOffset','RootzoneWetness_-90_45']}
        M,P,I=analyze(d,g,min(a.bootstrap,100) if a.smoke else a.bootstrap,a.min_n,a.min_blocks)
    keys=d[['sample_key','year','fips','state_alpha']].reset_index(drop=True)
    tables={'01_Environmental_Features':pd.concat([keys,env],axis=1),'02_Environmental_Coverage':pd.concat([keys,cov],axis=1),'03_Group_Assignments':pd.concat([keys,pd.DataFrame(g)],axis=1),'04_Fold_Thresholds':thresholds,'05_Stratum_Metrics':M,'06_Paired_Contrasts':P,'07_Physics_Timing_Interactions':I,'08_Phenology_Proxies':ph}
    for name,tab in tables.items(): tab.to_csv(out/f'JIA04_{name}.csv',index=False,encoding='utf-8-sig')
    notes=['Exploratory post-hoc analysis of frozen JIA02 LOYO predictions; not independent validation.','Positive gain means improvement. Interaction is difference of MSE gains, not a causal effect.','Environmental tertiles fitted on other years, pooled across states; low/high are relative, not agronomic stress thresholds.','All environmental summaries use state-heading windows for a common reference; missing retained as separate groups.','Unsupported local peaks are separate, never classified as zero offset.','Separate county and year cluster percentile intervals, unadjusted for multiple comparisons; no intervals with fewer than min-blocks or min-n. Seven years limit inference.','No original PP-SRL predictions in JIA02; PH-Hier is included, not relabeled PP-SRL.']
    mf.write_text(json.dumps(dict(status='SMOKE_COMPLETE' if a.smoke else 'COMPLETE',n=len(d),bootstrap=min(a.bootstrap,100) if a.smoke else a.bootstrap,min_n=a.min_n,min_blocks=a.min_blocks,inputs={k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()},notes=notes),indent=2),encoding='utf-8')
    (out/'JIA04_Readme.txt').write_text('\n'.join(notes),encoding='utf-8')
    print(P[(P.Variable.isin(['All','AbsPeakOffset'])) & (P.Model.isin(['L0','C1','B1']))][['Variable','Group','N','Model','Reference','Gain_RMSE','fips_RMSE_L95','fips_RMSE_U95']].round(5).to_string(index=False)); print('Finished:',out)

if __name__=='__main__': main()
