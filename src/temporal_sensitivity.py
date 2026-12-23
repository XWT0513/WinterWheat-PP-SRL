# -*- coding: utf-8 -*-
"""JIA revision: conditional window/proxy ablation on verified Base-Fusion OOF.
Place beside original E3.10 source. No changes to upstream files.
"""
import argparse, importlib.util, json, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent

def source(path):
    spec=importlib.util.spec_from_file_location('e310_original',path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def fixed_offsets(cal,df,anchor,tr):
    # Fixed state calendar date from outer training years only; use non-leap reference year.
    a=pd.read_csv(anchor); a['date']=pd.to_datetime(a.HEADED)
    a['doy365']=pd.to_datetime('2001-'+a.date.dt.strftime('%m-%d')).dt.dayofyear
    fit=a[a.year.isin(df.iloc[tr].year.unique())]
    med=fit.groupby('state_alpha').doy365.median().round().astype(int)
    days=df.state_alpha.map(med); assert days.notna().all()
    md=(pd.Timestamp('2001-01-01')+pd.to_timedelta(days-1,unit='D')).dt.strftime('%m-%d')
    h=pd.to_datetime(df.year.astype(str)+'-'+md).to_numpy(dtype='datetime64[D]')
    dt=cal['pentad_start_dates'].astype('datetime64[D]')
    return (dt-h[:,None]).astype('timedelta64[D]').astype(float)+np.maximum(cal['X_eligible_days']-1,0)/2

def block(m,cal,t,shift,which,physical):
    prod,ctx=m.productivity(cal,t,shift)
    prefixes=('state_','local_') if which=='dual' else ('local_',) if which=='local' else ('state_',)
    x=ctx.loc[:,ctx.columns.str.startswith(prefixes)]
    if physical: x=pd.concat([x,prod.loc[:,prod.columns.str.startswith(prefixes)]],axis=1)
    return x.to_numpy(float)

def paired(out,pairs,nboot):
    rows=[]; y=out.yield_t_ha.to_numpy(); rng=np.random.default_rng(2084)
    for kind,col in [('Year','year'),('County','fips')]:
        groups=list(out.groupby(col).indices.values()); n=np.array([len(i) for i in groups]); k=len(n)
        counts=rng.multinomial(k,np.full(k,1/k),size=nboot); sy=np.array([y[i].sum() for i in groups]); sy2=np.array([(y[i]**2).sum() for i in groups]); den=counts@sy2-(counts@sy)**2/(counts@n)
        for model,ref in pairs:
            s=np.array([np.sum((y[i]-out[model].to_numpy()[i])**2) for i in groups]); b=np.array([np.sum((y[i]-out[ref].to_numpy()[i])**2) for i in groups]); dr=np.sqrt(counts@s/(counts@n))-np.sqrt(counts@b/(counts@n)); d2=np.divide(counts@(b-s),den,out=np.full(len(den),np.nan),where=den>1e-12)
            rows.append(dict(Block=kind,Model=model,Reference=ref,NBlocks=k,Delta_RMSE=np.sqrt(s.sum()/n.sum())-np.sqrt(b.sum()/n.sum()),RMSE_CI025=np.quantile(dr,.025),RMSE_CI975=np.quantile(dr,.975),Delta_R2=(b.sum()-s.sum())/np.sum((y-y.mean())**2),R2_CI025=np.nanquantile(d2,.025),R2_CI975=np.nanquantile(d2,.975),BlocksImproved=int((s<b).sum())))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=HERE.parent/'results'); ap.add_argument('--source',type=Path,default=HERE/'spatiotemporal_residual.py'); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--bootstrap',type=int,default=5000); a=ap.parse_args()
    m=source(a.source); a.output=a.root/'JIA02_Phenology_Physics_Ablation_Results'; a.output=a.output/'SMOKE_NOT_FOR_PAPER' if a.smoke else a.output
    a.output.mkdir(parents=True,exist_ok=True); report=a.output/'Run_manifest.json'; report.write_text(json.dumps({'status':'RUNNING'}))
    for key,name in dict(a_root='E3_3a_Enhanced_Physical_Tensor_Results',b_root='E3_3b_Enhanced_Expert_Benchmark_Results',c_root='E3_3c_QualityAware_Heterogeneous_Fusion_Results',d_root='E3_3d_Champion_Fusion_and_Robustness_Results',m_root='E3_4a_PAMP_MultiPhase_TCN_Results',stress_root='E3_4b_Compound_Stress_Feature_Results').items(): setattr(a,key,a.root/name)
    full=SimpleNamespace(smoke=False,threads=a.threads)
    with threadpool_limits(limits=a.threads):
        df,folds,cm=m.load(a.c_root,a.a_root); m.verify_b(a.b_root,df,folds,cm); refs=m.load_refs(a,df,folds)
        d=m.load_heading(a.a_root/'E3_3a_heading_aligned_Tensor.npz',df); stress,cols=m.load_stress(a.stress_root,df,a.a_root); G=m.graphs(df); F,names=m.compact(d,stress['era_hours_sensitivity'],cols); R=m.regional_matrix(d)
        cal=m.load_calendar(a.a_root/'E3_3a_calendar_Tensor.npz',df); anchor=a.a_root/'01_State_Phenology_Anchors.csv'; t=m.heading_offsets(cal,df,a.a_root); ph,shift,valid,_=m.build_pheno(cal,t)
        Etable=m.physical_features(d,df,a,G); E=Etable.to_numpy(float); old8,old9,old6=m.previous_tables(a,df,Etable); e35=m.verify_e35(a,df,folds,refs,G,d,stress,cols)
        y=df.yield_t_ha.to_numpy(float); yy=df.year.to_numpy(); pred=[]; audit=[]
        for yr in (m.YEARS[:1] if a.smoke else m.YEARS):
            tr,te,_,_=folds[yr]; w=m.weights(yy[tr]); bi,bo,_,_,xi,zo,_,_=e35[yr]; r=y[tr]-bi
            _,_,h8e,*_=m.reconstruct_h9(a,df,d,F,E,R,G,tr,te,yr,w,e35,old8,old9,old6)
            O={'Prior_EB':m.prior(df,tr,te),'Fixed_ChampionFamily':bo,'S0_Ref_H8e':h8e}
            # Same original fixed residual learner, strength and feature budget for all candidates.
            v,sel=m.fixed_residual(xi,zo,r,w,full); O['Ridge_BaseFeatures']=bo+.5*v
            v,sel=m.fixed_residual(np.column_stack([xi,E[tr]]),np.column_stack([zo,E[te]]),r,w,full); O['Ridge_FullPhysical']=bo+.5*v
            ft=fixed_offsets(cal,df,anchor,tr)
            for label,tt,which in [('A',ft,'state'),('B',t,'state'),('C',t,'dual'),('L',t,'local')]:
                for phys in (False,True):
                    X=block(m,cal,tt,shift,which,phys); name=label+str(int(phys)); v,sel=m.fixed_residual(np.column_stack([xi,X[tr]]),np.column_stack([zo,X[te]]),r,w,full); O[name]=bo+.5*v
                    audit.append(dict(Year=yr,Model=name,Train=len(tr),Test=len(te),AddedFeatures=X.shape[1],Selected=len(sel),SelectedAdded=int((sel>=xi.shape[1]).sum()),SupportedLocal=int(valid[te].sum())))
            q=df.iloc[te].copy(); pred.append(pd.concat([q,pd.DataFrame(O,index=q.index)],axis=1)); print('Finished',yr,flush=True)
        out=pd.concat(pred,ignore_index=True); m.require(not out.sample_key.duplicated().any() and (a.smoke or len(out)==1112),'output keys'); m.require(np.isfinite(out[list(O)]).all().all(),'nonfinite predictions')
        m.report(out,df,SimpleNamespace(output=a.output,smoke=a.smoke,diagnostic_only=True),audit)
        pairs=[('B0','A0'),('B1','A1'),('C0','B0'),('C1','B1'),('L0','B0'),('L1','B1')]+[(s+'1',s+'0') for s in 'ABCL']+[('Ridge_FullPhysical','Ridge_BaseFeatures'),('S0_Ref_H8e','Ridge_FullPhysical'),('S0_Ref_H8e','Fixed_ChampionFamily')]
        if not a.smoke: paired(out,pairs,a.bootstrap).to_csv(a.output/'JIA02_Paired_Contrasts.csv',index=False,encoding='utf-8-sig')
        pd.concat([df[['sample_key','year','fips','state_alpha']],ph],axis=1).to_csv(a.output/'JIA02_Phenology_Proxies.csv',index=False,encoding='utf-8-sig')
        report.write_text(json.dumps(dict(status='SMOKE_COMPLETE' if a.smoke else 'COMPLETE',source_sha256=m.sha256_file(a.source),script_sha256=m.sha256_file(Path(__file__)),n=len(out),bootstrap=a.bootstrap,notes=['Conditional on archived Base-Fusion and original correction features; not full end-to-end window ablation.','C has more candidate features than B; L vs B is matched dimension.','Bootstrap conditional on seven retrospective years; no multiplicity adjustment; exploratory intervals.']),indent=2),encoding='utf-8')
if __name__=='__main__': main()
