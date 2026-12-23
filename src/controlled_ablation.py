# -*- coding: utf-8 -*-
"""Matched E3.8--E3.10 residual-stage ablation, conditional on archived upstream OOF.
Requires original E3.10 source and formal E3.3--E3.10 caches. Never overwrites them.
"""
import argparse, importlib.util, json, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent

def load_source(path):
    spec=importlib.util.spec_from_file_location('original_e310',path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def fixed_offsets(cal,df,anchor,tr):
    a=pd.read_csv(anchor); a['date']=pd.to_datetime(a.HEADED)
    a['doy']=pd.to_datetime('2001-'+a.date.dt.strftime('%m-%d')).dt.dayofyear
    med=a[a.year.isin(df.iloc[tr].year.unique())].groupby('state_alpha').doy.median().round().astype(int)
    days=df.state_alpha.map(med)
    if days.isna().any(): raise ValueError('Missing training-state anchor')
    md=(pd.Timestamp('2001-01-01')+pd.to_timedelta(days-1,unit='D')).dt.strftime('%m-%d')
    h=pd.to_datetime(df.year.astype(str)+'-'+md).to_numpy(dtype='datetime64[D]')
    return (cal['pentad_start_dates'].astype('datetime64[D]')-h[:,None]).astype('timedelta64[D]').astype(float)+np.maximum(cal['X_eligible_days']-1,0)/2

def feature_table(m,df,d,G,cal,t,local=True,physics=True,drop_timing=False):
    ph,shift,_,_=m.build_pheno(cal,t)
    if not local: shift=np.zeros(len(df))
    prod,ctx=m.productivity(cal,t,shift)
    geo=[c for c in ctx if any(c.startswith(f'local_{lo}_{hi}_') for lo,hi in [(-45,-15),(-15,10),(10,45)]) and any(c.endswith(s) for s in ['MODIS_modis_evi','S2_s2_ndmi','CLIM_sm_rootzone_mean','CLIM_vpd_mean_kpa_mean'])]
    if drop_timing:
        ph=ph.drop(columns=[c for c in ph if c.endswith(('_offset','_span')) or c in ('canopy_peak_proxy_median','peak_proxy_spread','peak_proxy_sources','local_shift_days','local_shift_supported')])
    parts=[ph]+([prod] if physics else [])+[ctx,m.spatial_context(df,ctx[geo],G),m.spline_features(d)]
    out=pd.concat(parts,axis=1)
    # When local shift is disabled, duplicated state/local window values are retained
    # to preserve candidate schema. Ranking can still change due to duplicated inputs.
    m.require(not out.columns.duplicated().any(),'duplicate features')
    return out

def combine(bo,v,h,g):
    old=.75*v+.25*h
    return bo+.5*old,bo+.5*(.75*old+.25*g)

def mixed(m,df,F,names,E,tr,te,r,w,a):
    K,info=m.make_kernels(df,F,names,E,tr,te,r,w,a)
    for name,M in m.kernel_candidates(K):
        if name=='S7_MixedEffect':
            p,*_=m.gp_blup(M,len(tr),r,w,m.KERNEL_CONFIG[name]); return p,info
    raise RuntimeError('Original mixed kernel missing')

def contrasts(out,pairs,nboot):
    y=out.yield_t_ha.to_numpy(); rows=[]; rng=np.random.default_rng(2084)
    for block,col in [('County','fips'),('Year','year')]:
        ix=list(out.groupby(col).indices.values()); k=len(ix); n=np.array([len(i) for i in ix]); counts=rng.multinomial(k,np.full(k,1/k),size=nboot); N=counts@n
        for model,ref in pairs:
            s=np.array([np.sum((y[i]-out[model].to_numpy()[i])**2) for i in ix]); b=np.array([np.sum((y[i]-out[ref].to_numpy()[i])**2) for i in ix]); delta=np.sqrt(counts@s/N)-np.sqrt(counts@b/N)
            # Centered bootstrap two-sided approximate p; Holm within each block family.
            point=np.sqrt(s.sum()/n.sum())-np.sqrt(b.sum()/n.sum()); p=(1+np.sum(np.abs(delta-point)>=abs(point)))/(nboot+1)
            rows.append(dict(Block=block,Model=model,Reference=ref,NBlocks=k,Delta_RMSE=point,CI025=np.quantile(delta,.025),CI975=np.quantile(delta,.975),P_boot=p,BlocksImproved=int((s<b).sum())))
    tab=pd.DataFrame(rows); tab['P_Holm']=np.nan
    for _,ix in tab.groupby('Block').groups.items():
        ids=tab.loc[ix].sort_values('P_boot').index; p=tab.loc[ids,'P_boot'].to_numpy(); tab.loc[ids,'P_Holm']=np.minimum(1,np.maximum.accumulate(p*np.arange(len(p),0,-1)))
    return tab

def self_test():
    b=np.array([1.,2.]); v=np.array([.2,-.2]); h=np.array([.4,.1]); g=np.array([-.1,.3]); p,q=combine(b,v,h,g)
    assert np.allclose(p,b+.375*v+.125*h) and np.allclose(q,b+.5*(.75*(.75*v+.25*h)+.25*g))
    df=pd.DataFrame(dict(year=[2017,2017,2018,2018],fips=['a','b','a','b'],yield_t_ha=[1.,2.,3.,4.],A=[1.,2.,3.,4.],B=[2.,3.,4.,5.]))
    z=contrasts(df,[('A','B')],100); assert np.allclose(z.Delta_RMSE,-1) and np.allclose(z.CI025,-1)
    print('Self-test passed (formula and paired bootstrap)')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=HERE.parent/'results'); ap.add_argument('--source',type=Path,default=HERE/'spatiotemporal_residual.py'); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--bootstrap',type=int,default=5000); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    if a.threads<1 or a.bootstrap<100: ap.error('threads >= 1 and bootstrap >= 100 required')
    m=load_source(a.source); a.diagnostic_only=False
    for key,name in dict(a_root='E3_3a_Enhanced_Physical_Tensor_Results',b_root='E3_3b_Enhanced_Expert_Benchmark_Results',c_root='E3_3c_QualityAware_Heterogeneous_Fusion_Results',d_root='E3_3d_Champion_Fusion_and_Robustness_Results',m_root='E3_4a_PAMP_MultiPhase_TCN_Results',stress_root='E3_4b_Compound_Stress_Feature_Results').items(): setattr(a,key,a.root/name)
    a.output=a.root/'JIA02b_Strict_Original_Framework_Ablation_Results'; a.output=a.output/'SMOKE_NOT_FOR_PAPER' if a.smoke else a.output; a.output.mkdir(parents=True,exist_ok=True)
    manifest=a.output/'Run_manifest.json'; manifest.write_text(json.dumps({'status':'RUNNING'}),encoding='utf-8')
    full=SimpleNamespace(smoke=False,threads=a.threads)
    with threadpool_limits(limits=a.threads):
        df,folds,cm=m.load(a.c_root,a.a_root); m.verify_b(a.b_root,df,folds,cm); refs=m.load_refs(a,df,folds)
        m.require(len(df)==1112 and df.fips.nunique()==218 and list(df.groupby('year').size())==m.COUNTS,'sample counts')
        d=m.load_heading(a.a_root/'E3_3a_heading_aligned_Tensor.npz',df); stress,cols=m.load_stress(a.stress_root,df,a.a_root); G=m.graphs(df); F,names=m.compact(d,stress['era_hours_sensitivity'],cols); R=m.regional_matrix(d)
        cal=m.load_calendar(a.a_root/'E3_3a_calendar_Tensor.npz',df); anchor=a.a_root/'01_State_Phenology_Anchors.csv'; t=m.heading_offsets(cal,df,a.a_root)
        E=m.physical_features(d,df,a,G); check=feature_table(m,df,d,G,cal,t); m.require(list(E)==list(check) and np.allclose(E,check,atol=1e-7,rtol=1e-6,equal_nan=True),'feature reconstruction mismatch')
        old8,old9,old6=m.previous_tables(a,df,E); e35=m.verify_e35(a,df,folds,refs,G,d,stress,cols)
        rt=a.root/'E3_10_PAMP_Spatiotemporal_MixedEffect_Residual_Results'; mf=json.loads((rt/'Run_manifest.json').read_text(encoding='utf-8')); m.require(mf.get('smoke') is False and mf.get('diagnostic_only') is False,'formal E3.10 required'); old10=m.read_csv(rt/'E3_10_Predictions_AllModels.csv'); m.require(len(old10)==len(df) and not old10.sample_key.duplicated().any() and set(old10.sample_key)==set(df.sample_key),'E3.10 keys')
        # APAR block removed in both v and g; all other features unchanged.
        no_phys=feature_table(m,df,d,G,cal,t,physics=False)
        no_local=feature_table(m,df,d,G,cal,t,local=False)
        no_local_phys=feature_table(m,df,d,G,cal,t,local=False,physics=False)
        y=df.yield_t_ha.to_numpy(float); yy=df.year.to_numpy(); pred=[]; audit=[]; inventory=[]
        for yr in (m.YEARS[:1] if a.smoke else m.YEARS):
            tr,te,_,_=folds[yr]; w=m.weights(yy[tr]); bi,bo,_,_,xi,zo,_,_=e35[yr]; r=y[tr]-bi
            _,_,h8e,*_=m.reconstruct_h9(a,df,d,F,E.to_numpy(float),R,G,tr,te,yr,w,e35,old8,old9,old6)
            C=m.curve_block(d,tr)[0].to_numpy(float); reg,_=m.region_predict(df,R,tr,te,r); _,_,az,bz,_=m.prep(np.column_stack([xi,C[tr]]),np.column_stack([zo,C[te]]),r,w,full,limit=40); loc,_=m.pair_ridge(df,tr,te,az,bz,r,w,G); h=np.clip(reg+loc,-.75,.75)
            def fit(T,label):
                A=T.to_numpy(float); v,sel=m.fixed_residual(np.column_stack([xi,A[tr]]),np.column_stack([zo,A[te]]),r,w,full); g,info=mixed(m,df,F,names,A,tr,te,r,w,full)
                audit.append(dict(Year=yr,Variant=label,AddedFeatures=A.shape[1],RidgeSelected=json.dumps(sel.tolist()),KernelSelected=json.dumps(info['physical_selected']),Train=len(tr),Test=len(te)))
                inventory.extend(dict(Year=yr,Variant=label,Feature=c) for c in T.columns); return v,g
            v,g=fit(E,'Full'); ph,pp=combine(bo,v,h,g)
            saved=m.align(old10[old10.year==yr],df,te,['S0_Ref_H8e',m.PRIMARY,'S7_MixedEffect']); err=max(np.max(abs(ph-h8e)),np.max(abs(ph-saved[:,0])),np.max(abs(pp-saved[:,1])),np.max(abs(bo+.5*g-saved[:,2])))
            m.require(err<1e-5,f'Original reproduction failed {yr}: {err}; check cache/version')
            O={'Prior_EB':m.prior(df,tr,te),'Fixed_ChampionFamily':bo,'S0_Ref_H8e':ph,'PP_SRL_Full':pp}
            ft=fixed_offsets(cal,df,anchor,tr)
            variants={'NoAPAR':no_phys,'NoLocalShift':no_local,'NoLocalShift_NoAPAR':no_local_phys,'FixedCalendarAddedBlock':feature_table(m,df,d,G,cal,ft,local=False),'NoLocalTimingFeatures':feature_table(m,df,d,G,cal,t,local=False,drop_timing=True)}
            for label,T in variants.items():
                vv,gg=fit(T,label); O['PH_'+label],O['PP_'+label]=combine(bo,vv,h,gg)
            # Replace removed branch by the existing v correction, preserving total strength.
            O['PH_NoHierarchy'],O['PP_NoHierarchy']=combine(bo,v,v,g)
            O['PP_NoMixed']=ph.copy()
            audit.append(dict(Year=yr,Variant='Reproduction',MaxAbsError=err,Train=len(tr),Test=len(te)))
            m.require(all(len(p)==len(te) and np.isfinite(p).all() for p in O.values()),'nonfinite prediction'); q=df.iloc[te].copy(); pred.append(pd.concat([q,pd.DataFrame(O,index=q.index)],axis=1)); print(f'Finished {yr}: reproduction max error {err:.3g}',flush=True)
        out=pd.concat(pred,ignore_index=True); m.require(not out.sample_key.duplicated().any() and (a.smoke or len(out)==1112),'output keys')
        m.report(out,df,SimpleNamespace(output=a.output,smoke=a.smoke,diagnostic_only=True),audit)
        for p in a.output.glob('E3_10_*.csv'): p.replace(p.with_name(p.name.replace('E3_10_','JIA02b_',1)))
        pairs=[(k,'S0_Ref_H8e' if k.startswith('PH_') else 'PP_SRL_Full') for k in O if k.startswith(('PH_','PP_')) and k!='PP_SRL_Full']; pairs += [('PP_NoLocalShift_NoAPAR','PP_NoLocalShift'),('PH_NoLocalShift_NoAPAR','PH_NoLocalShift')]
        if not a.smoke: contrasts(out,pairs,a.bootstrap).to_csv(a.output/'JIA02b_Paired_Contrasts.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(inventory).to_csv(a.output/'JIA02b_Feature_Inventory.csv',index=False,encoding='utf-8-sig')
        files=m.source_inventory(a); files.update({str(p):m.sha256_file(p) for p in [a.source,Path(__file__),rt/'Run_manifest.json',rt/'E3_10_Predictions_AllModels.csv']})
        manifest.write_text(json.dumps(dict(status='SMOKE_COMPLETE' if a.smoke else 'COMPLETE',n=len(out),threads=a.threads,bootstrap=a.bootstrap,files=files,notes=['Strict matched residual-stage comparisons only; upstream heading-aligned tensor, base OOF, compact features, curve and regional branches retained.','NoAPAR removes explicit APAR family including coverage, not all physical covariates.','NoLocalShift sets shift to zero in added windows; raw peak timing features remain. NoLocalTimingFeatures additionally removes explicit timing columns from added block.','FixedCalendarAddedBlock uses training-year state median date only in added block; upstream state heading remains.','NoHierarchy replaces h by v; NoMixed replaces mixed branch by existing PH correction, preserving total strength.','Fixed candidate feature budgets, ranking rerun per fold; duplicate windows may affect ranking.','Separate county/year bootstrap conditional on fixed OOF, approximate centered p and Holm within each block family; seven years, exploratory.']),ensure_ascii=False,indent=2),encoding='utf-8')
        print('Finished:',a.output,flush=True)
if __name__=='__main__': main()
