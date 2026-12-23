# -*- coding: utf-8 -*-
"""E3.8 PAMP dynamic phenology and physical productivity.
Single standalone experiment; existing E3.3a/3b/3c/3d/4a/4b/5/6 data only.
Retrospective LOYO, fixed candidate models, no test-label tuning. All learned
transforms fit only on training years. Raw expert inner OOF used for fixed
residual calibration; no meta-model hyperparameter selection on those targets.
Phenology and productivity are observational proxies, not ground truth or yield.
--diagnostic-only runs new standalone models without historical prediction caches.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(k,'4')
import argparse, hashlib, itertools, json, time, warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
warnings.filterwarnings('ignore',message='.*Mean of empty slice.*')
warnings.filterwarnings('ignore',message='.*All-NaN slice.*')
warnings.filterwarnings('ignore',message='.*Degrees of freedom.*')
ROOT=Path(__file__).resolve().parent.parent/'results'

YEARS=list(range(2017,2024))

COUNTS=[157,142,145,184,171,179,134]

C_MODELS=['Prior_EB','C0_B3b_DualEqual','C1_Historical_Tabular_Tree5','C2_AgroPhys_GBDT','C3_DualRep_TCN','C4_Historical_TCN_Equal','C5_Agro_TCN_Equal','C6_ThreeExpert_Equal','C7_ShrinkFusion','C8_QualityGate','C9_MissingAug_TCN','C9b_Agro_AugTCN_Equal','C10_C5_Wgeo','C10b_C0_Wgeo','C11_InnerSelected_Wgeo']

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read_csv(p):
    d=pd.read_csv(p,dtype={'fips':str,'sample_key':str});d['fips']=d.fips.str.zfill(5)
    require(np.array_equal((d.year.astype(str)+'_'+d.fips).to_numpy(str),d.sample_key.to_numpy(str)),f'键错误: {p}')
    return d

def prior(df,tr,te):
    a=df.iloc[tr];b=df.iloc[te];mu=a.yield_t_ha.mean();st=a.groupby('state_alpha').yield_t_ha.agg(['sum','count']);st=(st['sum']+8*mu)/(st['count']+8)
    ct=a.groupby('fips').yield_t_ha.agg(['sum','count']);cm=a.groupby('fips').state_alpha.first().map(st);cp=(ct['sum']+1.5*cm)/(ct['count']+1.5)
    return b.fips.map(cp).fillna(b.state_alpha.map(st)).fillna(mu).to_numpy(float)

def align(tab,df,idx,cols):
    keys=df.iloc[idx].sample_key.to_numpy(str)
    require(not tab.sample_key.duplicated().any() and set(tab.sample_key)==set(keys),'县年键集合不一致')
    tab=tab.set_index('sample_key').loc[keys]
    require(np.allclose(tab.yield_t_ha,df.iloc[idx].yield_t_ha,atol=1e-8,rtol=0),'标签不一致')
    vals=tab[cols].to_numpy(float);require(np.isfinite(vals).all(),'预测含非有限值');return vals

def load(root,a_root,allow_unverified=False):
    df=read_csv(a_root/'02_Master_Sample_Keys.csv');yy=df.year.to_numpy(int)
    require(len(df)==1112 and df.fips.nunique()==218 and not df.sample_key.duplicated().any(),'不是1112县年/218县正式样本')
    require(list(df.groupby('year').size().index)==YEARS and list(df.groupby('year').size())==COUNTS,'年份样本量错误')
    require(set(df.state_alpha)=={'KS','NE','OK'} and np.isfinite(df[['yield_t_ha','geo_lat','geo_lon']]).all().all() and (df.yield_t_ha>0).all(),'主表标签/坐标无效')
    require((df.geo_lat.between(33,44)&df.geo_lon.between(-104,-94)).all(),'坐标不在预期研究区范围')
    mf=json.loads((root/'Run_manifest.json').read_text(encoding='utf-8'))
    require(mf['models']==C_MODELS and mf['smoke'] is False,'需要正式E3.3c模型清单')
    require(mf.get('b_source_verified') is True or allow_unverified,'C缓存上游B签名未验证')
    require(mf.get('epochs')==42 and mf.get('seeds')==[2026,2057],'训练配置不是正式版本')
    outer=read_csv(root/'E3_3c_Predictions_AllModels.csv');inner=read_csv(root/'E3_3c_Inner_OOF.csv')
    require(len(outer)==len(df) and len(inner)==6*len(df) and set(inner.outer_year)==set(YEARS),'内外层预测不完整')
    require((inner.outer_year!=inner.year).all(),'内层预测包含外层测试年份')
    folds={}
    for yr in YEARS:
        tr=np.flatnonzero(yy!=yr);te=np.flatnonzero(yy==yr)
        with np.load(root/f'fold_{yr}.npz',allow_pickle=False) as z:
            require(str(z['signature'])==mf['signature'] and np.array_equal(z['tr'],tr) and np.array_equal(z['te'],te),f'{yr}缓存签名/索引异常')
            I=z['I'].copy();O=z['P'].copy()
        iv=align(inner[inner.outer_year==yr],df,tr,C_MODELS);ov=align(outer[outer.year==yr],df,te,C_MODELS)
        require(I.shape==iv.shape and O.shape==ov.shape and np.allclose(I,iv,atol=1e-8,rtol=0) and np.allclose(O,ov,atol=1e-8,rtol=0),f'{yr} CSV/NPZ不一致')
        for a in (I,O):
            require(np.allclose(a[:,5],(a[:,2]+a[:,4])/2,atol=1e-8,rtol=0),'C4等权关系不符')
        require(np.allclose(O[:,0],prior(df,tr,te),atol=1e-8,rtol=0),f'{yr} EB不符')
        for vy in np.unique(yy[tr]):
            m=yy[tr]==vy;require(np.allclose(I[m,0],prior(df,tr[~m],tr[m]),atol=1e-8,rtol=0),f'{yr}/{vy} 内层EB不符')
        folds[yr]=(tr,te,I,O)
    # C0=(B4+C3)/2 as verified by E3.3c source; optionally cross-check actual B folds.
    return df,folds,mf

def verify_b(root,df,folds,mf):
    manifest=json.loads((root/'Run_manifest.json').read_text(encoding='utf-8'))
    require(manifest['signature']==mf['b_signature'] and manifest['smoke'] is False,'B缓存签名不符')
    require(manifest['models'][4]=='B4_Spatial_GBDT' and manifest['models'][7]=='B7_DualRepresentation_TCN' and manifest['models'][10]=='B9_DualEqual','B模型列顺序错误')
    for yr,(tr,te,I,O) in folds.items():
        with np.load(root/f'fold_{yr}.npz',allow_pickle=False) as z:
            require(str(z['signature'])==manifest['signature'] and np.array_equal(z['tr'],tr) and np.array_equal(z['te'],te),'B索引/签名错误')
            for a,b in ((I,z['I']),(O,z['P'])):
                require(np.allclose(a[:,1],b[:,10],atol=1e-8,rtol=0) and np.allclose(a[:,4],b[:,7],atol=1e-8,rtol=0) and np.allclose(2*a[:,1]-a[:,4],b[:,4],atol=1e-8,rtol=0),'B4重建/缓存核验失败')

def graphs(df):
    out={};yy=df.year.to_numpy();lat=np.radians(df.geo_lat.to_numpy());lon=np.radians(df.geo_lon.to_numpy())
    for yr in YEARS:
        ix=np.flatnonzero(yy==yr);a=lat[ix];b=lon[ix];h=np.sin((a[:,None]-a)/2)**2+np.cos(a[:,None])*np.cos(a)*np.sin((b[:,None]-b)/2)**2;D=6371*2*np.arcsin(np.sqrt(np.clip(h,0,1)));np.fill_diagonal(D,np.inf)
        for k,sigma in itertools.product((4,8),(60.,150.,500.)):
            j=np.argsort(D,axis=1)[:,:k];r=np.arange(len(ix))[:,None];dist=D[r,j];v=np.exp(-.5*(dist**2-dist[:,:1]**2)/sigma**2);W=np.zeros_like(D);W[r,j]=v/v.sum(1,keepdims=True);out[yr,k,sigma]=(ix,W)
    return out

def smooth(p,pr,idx,G,k,sigma,alpha):
    if alpha==0:return p.copy()
    out=p.copy();loc={int(i):j for j,i in enumerate(idx)}
    for yr in YEARS:
        ix,W=G[yr,k,sigma];found=[int(i) in loc for i in ix]
        require(all(found) or not any(found),'空间图要求完整同年样本')
        if not any(found):continue
        j=np.array([loc[int(i)] for i in ix]);a=p[j]-pr[j];out[j]=pr[j]+(1-alpha)*a+alpha*(W@a)
    return out

def loss(y,p,yr):return float(np.mean([np.mean((y[yr==v]-p[yr==v])**2) for v in np.unique(yr)]))

def tune_graph(I,O,pi,po,tr,te,G,y,yr):
    best=(loss(y,I,yr),4,150.,0.)
    for k,s in itertools.product((4,8),(60.,150.,500.)):
        for a in (.1,.25,.4):
            z=loss(y,smooth(I,pi,tr,G,k,s,a),yr)
            if z<best[0]-1e-12:best=(z,k,s,a)
    cfg=best[1:];return smooth(I,pi,tr,G,*cfg),smooth(O,po,te,G,*cfg),cfg

def metrics(y,p,pr):
    e=p-y;return dict(Pooled_R2=r2_score(y,p),Anom_R2=r2_score(y-pr,p-pr),Skill_vs_EB=1-np.sum(e*e)/np.sum((y-pr)**2),RMSE=np.sqrt(np.mean(e*e)),MAE=np.mean(abs(e)),Bias=e.mean())

def finite(a):return np.where(np.isfinite(a),a,np.nan).astype(np.float32)

def zero(a):return np.nan_to_num(a,nan=0,posinf=0,neginf=0).astype(np.float32)

def cross_prior(df,tr):
    yy=df.year.to_numpy();p=np.full(len(tr),np.nan)
    for yr in np.unique(yy[tr]):
        m=yy[tr]==yr;p[m]=prior(df,tr[~m],tr[m])
    assert np.isfinite(p).all();return p

def weights(yr):
    _,inv,c=np.unique(yr,return_inverse=True,return_counts=True);w=1/c[inv];return w/w.mean()

def quality(d):
    ids=[j for j,n in enumerate(d['seq_names']) if n.startswith('S2_')];obs=d['X_obs_mask'][:,ids].astype(bool);e=d['X_eligible_days']>0;den=np.maximum(e.sum(1)*len(ids),1);q=obs.sum((1,2))/den
    # Single predetermined gate covariate: original S2 valid-pentad fraction. No year or labels.
    return q.astype(float)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_heading(path,df):
    with np.load(path,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    keys=df.sample_key.to_numpy(str);old=d['sample_keys'].astype(str)
    require(str(d['schema_version'])=='E3_3a_v1' and str(d['grid_mode'])=='heading_aligned','E3.3a schema/grid mismatch')
    require(len(set(old))==len(old)==len(keys) and set(old)==set(keys),'NPZ keys mismatch')
    lookup={k:i for i,k in enumerate(old)};ix=np.array([lookup[k] for k in keys])
    for k in d:
        if k.startswith('X_') or k in ('sample_keys','pentad_start_dates'):d[k]=d[k][ix]
    raw=d['X_seq_raw'];e=d['X_eligible_days']>0;o=d['X_obs_mask'].astype(bool)
    require(raw.shape==(len(df),45,27) and e.shape==(len(df),27) and np.array_equal(d['time_offsets'],np.arange(-90,45,5)),'heading shape/offset mismatch')
    require(len(set(d['seq_names']))==45 and np.array_equal(o,np.isfinite(raw)) and not np.any(o & ~e[:,None,:]),'raw mask mismatch')
    for a,m in [('X_seq','X_fill_mask'),('X_seq_smooth','X_smooth_fill_mask')]:
        v=d[a];require(v.shape==raw.shape and np.array_equal(np.isfinite(v)&~o,d[m].astype(bool)) and np.array_equal(v[o],raw[o]) and not np.any(np.isfinite(v)&~e[:,None,:]),'interpolation mask mismatch')
    require(d['X_carry'].shape==(len(df),12) and d['X_pheno'].shape==(len(df),6,27),'carry/pheno shape mismatch')
    require(np.array_equal(np.isfinite(d['X_carry']),d['X_carry_mask'].astype(bool)),'carry mask mismatch')
    return d

def load_stress(root,df,a_root):
    mf=json.loads((root/'Run_manifest.json').read_text(encoding='utf-8'));cols=mf['features']
    require(mf['schema']=='E3_4b_v1' and len(cols)==len(set(cols))==60,'stress schema mismatch')
    require(not any(x in cols for x in ('sample_key','year','fips','state_alpha','yield_t_ha')),'unexpected stress column')
    for n in ('02_Master_Sample_Keys.csv','01_State_Phenology_Anchors.csv','07_Run_Manifest.json'):
        require(sha256_file(a_root/n)==mf['source_files'][n]['sha256'],f'stress upstream hash mismatch: {n}')
    out={}
    for tag in ('strict','era_hours_sensitivity'):
        x=read_csv(root/f'Features_{tag}.csv');require(len(x)==len(df) and not x.sample_key.duplicated().any() and set(x.sample_key)==set(df.sample_key),'stress keys mismatch')
        require(set(x.columns)==set(cols)|{'sample_key','fips','year','state_alpha'},'unexpected stress columns')
        x=x.set_index('sample_key').loc[df.sample_key];require(np.array_equal(x.state_alpha.to_numpy(),df.state_alpha.to_numpy()),'stress state mismatch')
        out[tag]=finite(x[cols].apply(pd.to_numeric,errors='raise').to_numpy(float))
    return out,cols

def load_refs(args,df,folds):
    # Historical benchmark only; do not use tuned D5 or champion inner OOF to fit correction.
    droot=args.d_root;mroot=args.m_root
    dm=json.loads((droot/'Run_manifest.json').read_text(encoding='utf-8'))
    cm=json.loads((args.c_root/'Run_manifest.json').read_text(encoding='utf-8'))
    require(dm['c_signature']==cm['signature'],'D5 C signature mismatch')
    for yr in YEARS:require(dm['c_fold_hashes'][str(yr)]==sha256_file(args.c_root/f'fold_{yr}.npz'),'D5 upstream fold changed')
    mm=json.loads((mroot/'E3_4a_Run_Manifest.json').read_text(encoding='utf-8'))
    require(mm['smoke'] is False and mm['outer_years_run']==YEARS and mm['d5_loaded'],'need full E3.4a run')
    dp=read_csv(droot/'E3_3d_Predictions_AllModels.csv');mp=read_csv(mroot/'E3_4a_Predictions_AllModels.csv');mi=read_csv(mroot/'E3_4a_Inner_OOF.csv')
    fs=pd.read_csv(mroot/'E3_4a_Fold_Selection.csv').set_index('Outer_Year')
    require(len(dp)==len(mp)==len(df) and len(mi)==6*len(df) and (mi.outer_year!=mi.year).all(),'reference completeness error')
    out={};G=graphs(df);yy=df.year.to_numpy();y=df.yield_t_ha.to_numpy(float)
    def check_mp_cache(path,fit,val,p):
        with np.load(path,allow_pickle=False) as z:
            require(str(z['signature'])==mm['signature'] and np.array_equal(z['fit_idx'],fit) and np.array_equal(z['pred_idx'],val) and np.allclose(z['pred'],p,atol=1e-8,rtol=0),f'MPh cache mismatch: {path}')
    for yr,(tr,te,ci,co) in folds.items():
        D=align(dp[dp.year==yr],df,te,['D5_D1_Wgeo'])[:,0]
        O=align(mp[mp.year==yr],df,te,['D5_D1_Wgeo','MPh_TCN','D5_MPh_InnerBlend'])
        I=align(mi[mi.outer_year==yr],df,tr,['MPh_TCN'])[:,0]
        _,check_D,_=tune_graph((ci[:,2]+ci[:,10])/2,(co[:,2]+co[:,10])/2,ci[:,0],co[:,0],tr,te,G,y[tr],yy[tr])
        require(np.allclose(D,check_D,atol=1e-8,rtol=0),'D5 recomputation mismatch')
        check_mp_cache(mroot/'fold_cache'/f'outer_{yr}_test.npz',tr,te,O[:,1])
        for v in np.unique(yy[tr]):
            m=yy[tr]==v;check_mp_cache(mroot/'fold_cache'/f'outer_{yr}_inner_{v}.npz',tr[~m],tr[m],I[m])
        a=float(fs.loc[yr,'Alpha_MPh_InnerSelected'])
        require(np.allclose(D,O[:,0],atol=1e-8,rtol=0) and 0<=a<=1 and np.allclose(O[:,2],(1-a)*D+a*O[:,1],atol=1e-8,rtol=0),'E3.4a baseline formula mismatch')
        out[yr]=(I,O[:,1],D,O[:,2])
    return out

WINDOWS=[(-90,-45),(-45,-15),(-15,10),(10,45)]

def rel_features(d,df,tr,te):
    """Fold-relative pentad stress: training county q20 with state shrinkage.
    Cross-year references for train rows, full fit references for prediction rows.
    Not daily event counts or physiological drought thresholds."""
    a=d['X_seq_raw'];n=len(a);names=list(d['seq_names']);off=d['time_offsets'];f=df.fips.to_numpy();st=df.state_alpha.to_numpy();yy=df.year.to_numpy();sm=a[:,names.index('CLIM_sm_rootzone_mean')];heat=a[:,names.index('CLIM_tmax_c_max')];vpd=a[:,names.index('CLIM_vpd_mean_kpa_mean')];cold=a[:,names.index('CLIM_tmin_c_min')];result=np.full((n,16),np.nan,np.float32)
    def ref(fit,apply):
        q0=np.nanquantile(sm[fit],.2,axis=0);c0=np.nanmedian(cold[fit],axis=0);qq=np.full((len(apply),sm.shape[1]),np.nan);cc=qq.copy()
        for state in np.unique(st[apply]):
            ix=fit[st[fit]==state];q=np.nanquantile(sm[ix],.2,axis=0) if len(ix) else q0;c=np.nanmedian(cold[ix],axis=0) if len(ix) else c0;q=np.where(np.isfinite(q),q,q0);c=np.where(np.isfinite(c),c,c0)
            for fp in np.unique(f[apply][st[apply]==state]):
                ix=fit[f[fit]==fp];m=(f[apply]==fp)&(st[apply]==state)
                if len(ix):
                    v=np.nanquantile(sm[ix],.2,axis=0);w=np.isfinite(sm[ix]).sum(0);qq[m]=(np.where(np.isfinite(v),v,0)*w+3*q)/(w+3)
                    v=np.nanmedian(cold[ix],axis=0);w=np.isfinite(cold[ix]).sum(0);cc[m]=(np.where(np.isfinite(v),v,0)*w+3*c)/(w+3)
                else:qq[m]=q;cc[m]=c
        deficit=np.maximum(qq-sm[apply],0);cdef=np.maximum(cc-cold[apply],0);arr=[]
        for lo,hi in WINDOWS:
            m=(off>=lo)&(off<hi)
            for v in (deficit,deficit*np.maximum(heat[apply]-30,0),deficit*np.maximum(vpd[apply]-1.5,0),cdef):arr.append(np.nanmean(v[:,m],1))
        result[apply]=np.column_stack(arr)
    for v in np.unique(yy[tr]):ref(tr[yy[tr]!=v],tr[yy[tr]==v])
    ref(tr,te);return finite(result)

def filter_pair(X,Z,coverage=.2,maxzero=.98):
    """Train-only finite, variance, sparsity checks and median filling."""
    X=finite(X);Z=finite(Z);obs=np.isfinite(X);num=obs.sum(0);med=np.nanmedian(X,0);sd=np.nanstd(X,0);fraczero=((X==0)&obs).sum(0)/np.maximum(num,1)
    keep=(num>=max(5,coverage*len(X)))&np.isfinite(sd)&(sd>1e-6)&(fraczero<maxzero)
    require(keep.any(),'No train-fold useful features')
    a=X[:,keep];b=Z[:,keep];m=med[keep];return np.where(np.isfinite(a),a,m),np.where(np.isfinite(b),b,m),np.flatnonzero(keep)

def rank_features(a,y,w,limit,seed,threads,smoke):
    # supervised feature selection only on current fit labels; fixed feature budget.
    if a.shape[1]<=limit:return np.arange(a.shape[1])
    m=ExtraTreesRegressor(n_estimators=12 if smoke else 120,min_samples_leaf=7,max_features=.6,n_jobs=threads,random_state=seed).fit(a,y,sample_weight=w)
    return np.argsort(-m.feature_importances_,kind='stable')[:limit]

FIX_GRAPH=(4,150.,.25)

def correction_features(df,d,rawF,stress,cols,tr,te,ci,co,mi,mo,bi,bo):
    rel=rel_features(d,df,tr,te);names=list(d['seq_names']);off=d['time_offsets'];a=d['X_seq_raw'];compact=[]
    for n in ('CLIM_sm_rootzone_mean','CLIM_tmin_c_min','CLIM_vpd_mean_kpa_mean','MODIS_modis_evi','S2_s2_ndmi','S2_s2_ndre','MODIS_lst_day_c'):
        for lo,hi in WINDOWS:
            v=a[:,names.index(n),(off>=lo)&(off<hi)];compact.append(np.nanmean(v,1))
    cov=quality(d);loc=df[['geo_lat','geo_lon']].to_numpy(float);f=np.column_stack([stress,rel,np.column_stack(compact),cov,loc]);
    def attach(ix,c,m,b):
        # Raw C experts and MPh only; no residual of validation/test labels as feature.
        return np.column_stack([f[ix],b,c[:,0],c[:,2]-c[:,10],c[:,4]-c[:,10],m-c[:,10],c[:,2]-c[:,0],c[:,10]-c[:,0]])
    return attach(tr,ci,mi,bi),attach(te,co,mo,bo)

def correct(X,Z,r,w,args):
    a,b,_=filter_pair(X,Z,coverage=.2,maxzero=.98);sel=rank_features(a,r,w,32,2031,args.threads,args.smoke);a,b=a[:,sel],b[:,sel];mu=a.mean(0);sd=np.maximum(a.std(0),1e-5);az=np.clip((a-mu)/sd,-5,5);bz=np.clip((b-mu)/sd,-5,5)
    ridge=Ridge(alpha=100.).fit(az,r,sample_weight=w).predict(bz)
    et=ExtraTreesRegressor(n_estimators=12 if args.smoke else 240,min_samples_leaf=18,max_depth=4,max_features=.7,n_jobs=args.threads,random_state=2031).fit(a,r,sample_weight=w).predict(b)
    return np.clip(ridge,-.75,.75),np.clip(et,-.75,.75),len(sel)

# Compact physical descriptors, fixed before running. No use of historical Master
# current-year features; same season cutoff as E3.3a; state-year is a joint context.
PHYS = ('CLIM_sm_rootzone_mean','CLIM_sm_rootzone_wetness_mean','CLIM_tmin_c_min',
        'CLIM_tmax_c_max','CLIM_tmean_c_mean','CLIM_vpd_mean_kpa_mean',
        'CLIM_precip_mm_sum','CLIM_solar_radiation_mj_m2_sum','CLIM_heat_hours_30_sum',
        'MODIS_modis_evi','MODIS_modis_fpar','MODIS_lst_day_minus_tmean_proxy_c',
        'S1_s1_cr_db','S2_s2_ndmi','S2_s2_ndre')
STRESS = ('early_tmin_min','pre_tmin_min','pre_rootzone_min','head_tmin_min',
          'head_heat_hours30','head_rootzone_min','head_rain3d_max',
          'head_solar_total','post_heat_hours30','post_rootzone_min',
          'post_rain3d_max','post_solar_total','post_s2_ndmi_slope10d',
          'post_s2_ndre_slope10d','post_modis_fpar_slope10d')

def compact(d,stress,cols):
    a=d['X_seq_raw']; off=d['time_offsets']; names=list(d['seq_names']); days=d['X_eligible_days']; v=[]; labels=[]
    for lo,hi in WINDOWS:
        m=(off>=lo)&(off<hi); elig=(days[:,m]>0).sum(1)
        for name in PHYS:
            x=a[:,names.index(name),m]; ok=np.isfinite(x); n=ok.sum(1)
            if name.endswith('_sum'):
                den=np.sum(np.where(ok,days[:,m],0),1); val=np.divide(np.nansum(x,1),den,out=np.full(len(x),np.nan),where=(den>0)&(n>=.5*elig))
            else:val=np.where((n>0)&(n>=.25*elig),np.nanmedian(x,1),np.nan)
            v.append(val);labels.append(f'{lo}_{hi}_{name}')
    for name in STRESS:v.append(stress[:,cols.index(name)]);labels.append(name)
    v.append(quality(d));labels.append('S2_quality')
    return finite(np.column_stack(v)),labels

def standard(F,fit,apply):
    A=F[fit]; B=F[apply]; med=np.nanmedian(A,0); sd=np.nanstd(A,0); keep=(np.isfinite(med)&np.isfinite(sd)&(sd>1e-6)&(np.isfinite(A).mean(0)>=.4))
    require(keep.any(),'No useful features')
    def tx(x):
        a=x[:,keep];mask=np.isfinite(a);return np.clip(np.where(mask,(a-med[keep])/sd[keep],0),-5,5),mask
    return (*tx(A),*tx(B),np.flatnonzero(keep))

def pair_predict(df,F,fit,val,args):
    """Symmetric same-county training pairs only. Labels in fit only.
    Fit target differences, predict against every observed fit-year anchor.
    Pair rows are correlated, not new independent samples. Fixed ridge and ET.
    Missing differences zeroed only with explicit pair-valid features; no label imputation.
    """
    A,am,B,bm,keep=standard(F,fit,val); f=df.fips.to_numpy();yy=df.year.to_numpy();y=df.yield_t_ha.to_numpy(float)
    fl=f[fit];fv=f[val];loc=df[['geo_lat','geo_lon']].to_numpy(float); center=loc[fit].mean(0);scale=np.maximum(loc[fit].std(0),1e-6);g=np.clip((loc-center)/scale,-4,4)
    def design(a,am,b,bm,gg):
        common=am&bm;delta=np.where(common,a-b,0);mid=np.where(common,(a+b)/2,0)
        # Antisymmetric model enforced by predict(d)-predict(-d), including interactions.
        return np.column_stack([delta,mid,common.astype(float),gg,delta*gg[:,0:1],delta*gg[:,1:2]])
    p=[];q=[];wt=[]
    for fp in np.unique(fl):
        j=np.flatnonzero(fl==fp);pairs=list(itertools.combinations(j,2));n=len(pairs)
        if not n:continue
        for i,k in pairs:p.extend([i,k]);q.extend([k,i]);wt.extend([1/(2*n)]*2)
    p=np.array(p,int);q=np.array(q,int);wt=np.array(wt);require(len(p)>0,'No paired training records');wt/=wt.mean()
    x=design(A[p],am[p],A[q],am[q],g[fit[p]]);t=y[fit[p]]-y[fit[q]]
    nfeat=A.shape[1]; linear=np.r_[np.arange(nfeat),np.arange(3*nfeat+2,5*nfeat+2)]
    ridge=Ridge(alpha=120.,fit_intercept=False).fit(x[:,linear],t,sample_weight=wt)
    et=ExtraTreesRegressor(n_estimators=20 if args.smoke else 280,min_samples_leaf=12,max_features=.65,max_depth=9,n_jobs=args.threads,random_state=2042).fit(x,t,sample_weight=wt)
    pr=prior(df,fit,val);out=np.column_stack([pr,pr]);counts=np.zeros(len(val),int)
    ii=[];jj=[]
    for i,fp in enumerate(fv):
        j=np.flatnonzero(fl==fp);counts[i]=len(j);ii.extend([i]*len(j));jj.extend(j)
    ii=np.array(ii,int);jj=np.array(jj,int)
    if len(ii):
        a=B[ii];m=bm[ii];gg=g[val[ii]]
        forward=design(a,m,A[jj],am[jj],gg);reverse=design(A[jj],am[jj],a,m,gg)
        dr=.5*(ridge.predict(forward[:,linear])-ridge.predict(reverse[:,linear]));dt=.5*(et.predict(forward)-et.predict(reverse))
        w=(.25+(m&am[jj]).mean(1))*np.exp(-abs(yy[val[ii]]-yy[fit[jj]])/8.)
        den=np.bincount(ii,weights=w,minlength=len(val));good=den>0;s=counts/(counts+1.5)
        for k,pred in enumerate((dr,dt)):
            agg=np.bincount(ii,weights=w*(y[fit[jj]]+pred),minlength=len(val))
            out[good,k]=(1-s[good])*pr[good]+s[good]*agg[good]/den[good]
    require(np.isfinite(out).all(),'Analog prediction nonfinite');return out,counts,len(p)


def verify_e35(args,df,folds,refs,G,d,stress,cols):
    root=args.root/'E3_5_PAMP_Final_Unified_Optimization_Results';mf=json.loads((root/'Run_manifest.json').read_text(encoding='utf-8'))
    require(mf['smoke'] is False and mf['qc']=='strict' and mf['epochs']==42 and mf['seeds']==[2026,2057,2088],'E3.5 formal settings mismatch')
    tab=read_csv(root/'E3_5_Predictions_AllModels.csv');require(len(tab)==len(df),'E3.5 incomplete')
    result={}
    for yr,(tr,te,ci,co) in folds.items():
        mi,mo,D5,champ=refs[yr];pi=ci[:,0];po=co[:,0]
        bi=.75*smooth((ci[:,2]+ci[:,10])/2,pi,tr,G,*FIX_GRAPH)+.25*mi;bo=.75*smooth((co[:,2]+co[:,10])/2,po,te,G,*FIX_GRAPH)+.25*mo
        p=align(tab[tab.year==yr],df,te,['Prior_EB','Ref_E34a_Champion','Fixed_ChampionFamily','Residual_ERA_Ridge','Residual_Strict_Ridge'])
        require(np.allclose(p[:,:3],np.column_stack([po,champ,bo]),atol=1e-8,rtol=0),'E3.5 fixed base/reference mismatch')
        # Recompute original residual model from raw OOF, not from E3.5 tuned predictions.
        X,Z=correction_features(df,d,None,stress['era_hours_sensitivity'],cols,tr,te,ci,co,mi,mo,bi,bo)
        r=df.yield_t_ha.to_numpy(float)[tr]-bi;rr,_,_=correct(X,Z,r,weights(df.year.to_numpy()[tr]),SimpleNamespace(smoke=False,threads=args.threads))
        delta=float(np.max(abs(bo+.5*rr-p[:,3])))
        require(delta<1e-5,f'E3.5 ERA Ridge recomputation mismatch {yr}: {delta}; check package versions and original cache')
        result[yr]=(bi,bo,p[:,3],p[:,4],X,Z,rr,delta)
    return result

from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from scipy.interpolate import BSpline
from scipy.special import expit
from scipy.linalg import lstsq
from scipy.stats import rankdata


def load_calendar(path,df):
    with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    old=d['sample_keys'].astype(str);keys=df.sample_key.to_numpy(str)
    require(str(d['schema_version'])=='E3_3a_v1' and str(d['grid_mode'])=='calendar','calendar schema')
    require(len(set(old))==len(old)==len(keys) and set(old)==set(keys),'calendar keys')
    idx=pd.Index(old).get_indexer(keys)
    for k in d:
        if k.startswith('X_') or k in ('sample_keys','pentad_start_dates'):d[k]=d[k][idx]
    x=d['X_seq_raw'];e=d['X_eligible_days'];o=d['X_obs_mask'].astype(bool)
    require(x.shape==(len(df),45,37) and np.array_equal(d['time_offsets'],np.arange(0,185,5)),'calendar dimensions')
    require(np.array_equal(o,np.isfinite(x)) and not np.any(o & ~(e[:,None,:]>0)),'calendar raw mask')
    return d


def heading_offsets(cal,df,root):
    a=pd.read_csv(root/'01_State_Phenology_Anchors.csv');require(len(a)==21 and not a.duplicated(['state_alpha','year']).any(),'anchor table')
    h=df[['state_alpha','year']].merge(a[['state_alpha','year','HEADED']],on=['state_alpha','year'],how='left',validate='many_to_one')
    require(h.HEADED.notna().all(),'missing heading anchor')
    # actual center of eligible interval; never treat the truncated last bin as five days.
    dt=cal['pentad_start_dates'].astype('datetime64[D]');day=(dt-pd.to_datetime(h.HEADED).to_numpy(dtype='datetime64[D]')[:,None]).astype('timedelta64[D]').astype(float)
    return day+np.maximum(cal['X_eligible_days']-1,0)/2


def curve(x,t,eligible):
    """Within-sample local linear smoother. No extrapolation or long-gap filling.
    At least 5 raw bins spanning 25 days; at least 2 points within 15 days at each evaluation.
    """
    good=np.isfinite(x)&eligible;out=np.full(len(x),np.nan)
    if good.sum()<5 or np.ptp(t[good])<25:return out
    u=t[good];v=x[good]
    for j in np.flatnonzero(eligible):
        if t[j]<u.min() or t[j]>u.max():continue
        dx=u-t[j];m=abs(dx)<=15
        if m.sum()<2 or np.min(abs(dx))>10:continue
        w=np.exp(-.5*(dx[m]/8)**2);A=np.column_stack([np.ones(m.sum()),dx[m]])
        out[j]=np.linalg.solve(A.T@(w[:,None]*A)+np.diag([1e-8,.1]),A.T@(w*v[m]))[0]
    return out


def build_pheno(cal,t):
    x=cal['X_seq_raw'];names=list(cal['seq_names']);eligible=cal['X_eligible_days']>0;n=len(x)
    sources=('MODIS_modis_evi','MODIS_modis_lai','S2_s2_evi','S2_s2_ndre')
    out={};peaks=[];curves={}
    for name in sources:
        a=np.full((n,9),np.nan);z=np.full((n,37),np.nan)
        for i in range(n):
            v=x[i,names.index(name)];u=t[i];ok=eligible[i];z[i]=s=curve(v,u,ok)
            good=np.isfinite(s);a[i,8]=np.isfinite(v).sum()/max(ok.sum(),1)
            cand=np.flatnonzero(good&(u>=-40)&(u<=35))
            if len(cand)<4:continue
            j=cand[np.argmax(s[cand])];left=np.flatnonzero(good&(u<u[j]));right=np.flatnonzero(good&(u>u[j]))
            if len(left)<2 or len(right)<1:continue
            # Peak at search boundary / no supported decline => no reliable timing.
            if j==cand[0] or j==cand[-1]:continue
            floor=np.nanpercentile(s[good],10);amp=s[j]-floor
            if amp<(.15 if 'lai' in name else .035):continue
            if np.nanmin(s[right])>s[j]-.08*amp:continue
            a[i,:3]=[u[j],s[j],amp]
            rise=left[s[left]<=floor+.5*amp];fall=right[s[right]<=floor+.8*amp]
            if len(rise):a[i,3]=u[rise[-1]];a[i,5]=u[j]-u[rise[-1]]
            if len(fall):a[i,4]=u[fall[0]];a[i,6]=u[fall[0]]-u[j]
            adj=good[1:]&good[:-1];dv=np.diff(s)/np.maximum(np.diff(u),1)
            ix=np.flatnonzero(adj&(u[1:]<=u[j]));
            if len(ix):a[i,7]=np.max(dv[ix])*10
        for k,suf in enumerate(('peak_offset','peak_value','amplitude','half_rise_offset','decline80_offset','rise_span','decline_span','max_rise_per10d','raw_coverage')):out[f'{name}_{suf}']=a[:,k]
        peaks.append(a[:,0]);curves[name]=z
    pk=np.column_stack(peaks);cnt=np.isfinite(pk).sum(1);shift=np.nanmedian(pk,1)
    spread=np.nanmax(pk,1)-np.nanmin(pk,1)
    # bounded proxy shift, only if >=2 sources agree to within 20 days; otherwise use state anchor.
    valid=(cnt>=2)&(spread<=20);shift=np.where(valid,np.clip(shift,-20,20),0)
    out['canopy_peak_proxy_median']=np.nanmedian(pk,1);out['peak_proxy_spread']=spread;out['peak_proxy_sources']=cnt;out['local_shift_days']=shift;out['local_shift_supported']=valid.astype(float)
    return pd.DataFrame(out),shift,valid,curves


def window_stat(v,mask,days,mode='mean',minimum=.5):
    good=mask&np.isfinite(v);n=good.sum(1);den=mask.sum(1);coverage=np.divide(n,den,out=np.zeros(len(v),float),where=den>0)
    if mode=='rate':
        dur=np.sum(np.where(good,days,0),1);z=np.divide(np.nansum(np.where(good,v,np.nan),1),dur,out=np.full(len(v),np.nan),where=dur>0)
    elif mode=='sum':z=np.nansum(np.where(good,v,np.nan),1);z=np.where(n==den,z,np.nan)
    else:z=np.nanmean(np.where(good,v,np.nan),1)
    return np.where((coverage>=minimum)&(n>0),z,np.nan),coverage


def productivity(cal,t,shift):
    names=list(cal['seq_names']);x=cal['X_seq_raw'];days=cal['X_eligible_days'].astype(float);eligible=days>0
    get=lambda n:x[:,names.index(n)].astype(float)
    rad=get('CLIM_solar_radiation_mj_m2_sum');fp=get('MODIS_modis_fpar');temp=get('CLIM_tmean_c_mean');wet=get('CLIM_sm_rootzone_wetness_mean');vpd=get('CLIM_vpd_mean_kpa_mean')
    # Raw matched pentads only. fPAR and weather are aggregates with nonidentical support.
    apar=.45*rad*np.where((fp>=0)&(fp<=1),fp,np.nan)
    ft=np.clip(np.minimum((temp-0)/15,(35-temp)/15),0,1)
    fw=np.clip(wet/.65,0,1);fv=np.clip(1/(1+np.maximum(vpd-1,0)),0,1)
    prod={'APAR':apar,'APAR_T':apar*ft,'APAR_W':apar*fw,'APAR_VPD':apar*fv,'APAR_TWV':apar*ft*fw*fv}
    out={};ctx={}
    for label,delta in [('state',np.zeros(len(x))),('local',shift)]:
        tt=t-delta[:,None]
        for lo,hi in [(-90,45),(-90,-45),(-45,-15),(-15,10),(10,45)]:
            m=eligible&(tt>=lo)&(tt<hi);tag=f'{label}_{lo}_{hi}'
            for name,v in prod.items():
                r,c=window_stat(v,m,days,'rate');out[f'{tag}_{name}_per_observed_day']=r;out[f'{tag}_{name}_coverage']=c
                if name in ('APAR','APAR_TWV'):out[f'{tag}_{name}_complete_sum']=window_stat(v,m,days,'sum',1.)[0]
            # state/local paired raw window summaries, not new interpolated sequences.
            for name in ('MODIS_modis_evi','MODIS_modis_lai','S2_s2_ndmi','S2_s2_ndre','CLIM_sm_rootzone_mean','CLIM_vpd_mean_kpa_mean','CLIM_tmin_c_min','CLIM_tmax_c_max','CLIM_precip_mm_sum'):
                r,c=window_stat(get(name),m,days,'rate' if name.endswith('_sum') else 'mean');ctx[f'{tag}_{name}']=r
    return pd.DataFrame(out),pd.DataFrame(ctx)


def spatial_context(df,F,G):
    # Joint same-year covariates only. Leave target county out of neighborhood.
    vals=F.to_numpy(float);out=np.full_like(vals,np.nan);ranks=np.full_like(vals,np.nan)
    for yr in YEARS:
        ix,W=G[yr,8,150.];v=vals[ix];ok=np.isfinite(v);den=W@ok.astype(float);avg=np.divide(W@np.where(ok,v,0),den,out=np.full_like(v,np.nan),where=den>=.25)
        out[ix]=v-avg
        for st in ('KS','NE','OK'):
            j=np.flatnonzero(df.state_alpha.to_numpy()[ix]==st)
            for k in range(v.shape[1]):
                g=j[np.isfinite(v[j,k])]
                if len(g)>=5:ranks[ix[g],k]=(rankdata(v[g,k],method='average')-.5)/len(g)
    return pd.DataFrame(np.column_stack([out,ranks]),columns=[f'neighbor_delta_{n}' for n in F]+[f'state_rank_{n}' for n in F])


def spline_features(d):
    # Fixed smooth basis at nominal heading-relative bin centers; only observed raw bins fit coefficients. Penalized coefficients are summaries, not observed trajectories.
    x=d['X_seq_raw'];t=d['time_offsets'].astype(float)+2;eligible=d['X_eligible_days']>0
    knots=np.r_[[-90]*4,[-60,-30,0,25],[45]*4];B=BSpline.design_matrix(t,knots,3).toarray();p=B.shape[1];pen=np.diff(np.eye(p),2,axis=0);names=list(d['seq_names']);out={}
    for name in ('MODIS_modis_evi','MODIS_modis_lai','MODIS_modis_fpar','S2_s2_ndmi','S2_s2_ndre','S1_s1_cr_db','CLIM_sm_rootzone_mean','CLIM_tmean_c_mean','CLIM_vpd_mean_kpa_mean','CLIM_precip_mm_sum','CLIM_solar_radiation_mj_m2_sum'):
        a=x[:,names.index(name)].astype(float)
        if name.endswith('_sum'):a=np.divide(a,d['X_eligible_days'],out=np.full_like(a,np.nan),where=d['X_eligible_days']>0)
        co=np.full((len(x),p),np.nan)
        for i,v in enumerate(a):
            m=np.isfinite(v)&eligible[i]
            if m.sum()<5 or np.ptp(t[m])<25:continue
            A=B[m];co[i]=np.linalg.solve(A.T@A+.7*(pen.T@pen)+.03*np.eye(p),A.T@v[m])
        for j in range(p):out[f'{name}_spline_{j}']=co[:,j]
        out[f'{name}_spline_coverage']=np.isfinite(a).sum(1)/np.maximum(eligible.sum(1),1)
    return pd.DataFrame(out)


def prep(X,Z,r,w,args,limit=70,rank=True):
    a,b,idx=filter_pair(X,Z,coverage=.3,maxzero=.98)
    # Use train medians from filter_pair; standardized train scale only.
    if rank:
        q=rank_features(a,r,w,limit,2081,args.threads,args.smoke);a=a[:,q];b=b[:,q];idx=idx[q]
    mu=a.mean(0);sd=np.maximum(a.std(0),1e-6);az=np.clip((a-mu)/sd,-5,5);bz=np.clip((b-mu)/sd,-5,5)
    return a,b,az,bz,idx


def physical_expert(X,Z,r,w,args):
    a,b,az,bz,idx=prep(X,Z,r,w,args)
    ridge=Ridge(alpha=100.).fit(az,r,sample_weight=w).predict(bz)
    et=ExtraTreesRegressor(n_estimators=16 if args.smoke else 200,min_samples_leaf=8,max_depth=9,max_features=.65,random_state=2082,n_jobs=args.threads).fit(a,r,sample_weight=w).predict(b)
    return .5*(ridge+et),len(idx)


def functional_expert(X,Z,r,w,args):
    a,b,az,bz,idx=prep(X,Z,r,w,args,rank=False)
    k=min(16,az.shape[1],len(az)-1);pca=PCA(n_components=k,svd_solver='full');u=pca.fit_transform(az);v=pca.transform(bz)
    pr=Ridge(alpha=50).fit(u,r,sample_weight=w).predict(v)
    # sklearn PLS has no sample_weight; the PLS member is county-year weighted.
    pls=PLSRegression(n_components=min(6,az.shape[1],len(az)-1),scale=False,max_iter=500).fit(az,r);pp=pls.predict(bz).reshape(-1)
    return .5*(pr+pp),len(idx)


def fixed_residual(X,Z,r,w,args):
    a,b,az,bz,idx=prep(X,Z,r,w,args,limit=40)
    ridge=Ridge(alpha=150.).fit(az,r,sample_weight=w).predict(bz)
    return np.clip(ridge,-.75,.75),idx


def report(out,df,args,meta):
    y=out.yield_t_ha.to_numpy();pr=out.Prior_EB.to_numpy();yy=out.year.to_numpy();years=np.unique(yy)
    models=[k for k in out if k not in df];ref='F0_Ref_E36_Champion' if 'F0_Ref_E36_Champion' in models else 'Prior_EB';p0=out[ref].to_numpy();r0=r2_score(y,p0)
    rows=[];annual=[];boot=[];bygroup=[];rng=np.random.default_rng(2084)
    for kind,group in [('Year',yy),('County',out.fips.to_numpy())]:
        uniq=np.unique(group);ii=[np.flatnonzero(group==k) for k in uniq];n=np.array([len(i) for i in ii]);sy=np.array([y[i].sum() for i in ii]);sy2=np.array([(y[i]**2).sum() for i in ii]);draw=rng.integers(0,len(ii),(5000,len(ii)));counts=np.stack([(draw==j).sum(1) for j in range(len(ii))],1);den=counts@sy2-(counts@sy)**2/(counts@n);ss0=np.array([np.sum((y[i]-p0[i])**2) for i in ii])
        for name in models:
            p=out[name].to_numpy();ss=np.array([np.sum((y[i]-p[i])**2) for i in ii]);d=np.divide(counts@(ss0-ss),den,out=np.full(len(den),np.nan),where=den>1e-12)
            boot.append(dict(Block=kind,Model=name,Reference=ref,Delta_R2=r2_score(y,p)-r0,CI025=np.nanquantile(d,.025),CI975=np.nanquantile(d,.975),BlocksImproved=int((ss<ss0-1e-12).sum()),NBlocks=len(ii)))
    for name in models:
        p=out[name].to_numpy();m=metrics(y,p,pr);rows.append(dict(Model=name,**m,Delta_R2=m['Pooled_R2']-r0,Mean_Year_R2=np.mean([r2_score(y[yy==yr],p[yy==yr]) for yr in years])))
        for yr in years:
            ix=yy==yr;e=p[ix]-y[ix];annual.append(dict(Model=name,Year=yr,N=int(ix.sum()),R2=r2_score(y[ix],p[ix]),RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),Bias=e.mean(),SSE=np.sum(e**2)))
        for (yr,st),ix in out.groupby(['year','state_alpha']).indices.items():
            e=p[ix]-y[ix];bygroup.append(dict(Model=name,Year=yr,State=st,N=len(ix),Bias=e.mean(),RMSE=np.sqrt(np.mean(e**2)),SSE=np.sum(e**2)))
    M=pd.DataFrame(rows).sort_values('Pooled_R2',ascending=False);b=pd.DataFrame(boot)
    for name,t in [('Metrics',M),('Yearly',pd.DataFrame(annual)),('Predictions_AllModels',out),('Paired_YearBootstrap',b[b.Block=='Year']),('Paired_CountyBootstrap',b[b.Block=='County']),('Fold_Diagnostics',pd.DataFrame(meta)),('StateYear_Error',pd.DataFrame(bygroup))]:t.to_csv(args.output/f'E3_8_{name}.csv',index=False,encoding='utf-8-sig')
    out[models].subtract(y,axis=0).corr().to_csv(args.output/'E3_8_ErrorCorrelation.csv',encoding='utf-8-sig')
    print(M.round(4).to_string(index=False),flush=True)
    if not args.smoke and not args.diagnostic_only:
        e=y-p0;sst=np.sum((y-y.mean())**2);sse=np.sum(e**2);sy=out.state_alpha+'_'+out.year.astype(str)
        design={k:pd.get_dummies(v,dtype=float).to_numpy() for k,v in [('year',out.year),('state_year',sy),('county',out.fips)]};o=[]
        for label,keys in [('year',['year']),('state_year',['state_year']),('county',['county']),('joint_stateyear_county',['state_year','county'])]:
            A=np.column_stack([design[k] for k in keys]);coef,_,rank,_=lstsq(A,e,lapack_driver='gelsy');ss=np.sum((e-A@coef)**2);o.append(dict(Group=label,Reference=ref,Reference_R2=r0,Oracle_R2=1-ss/sst,SSE_Fraction_Removable=1-ss/sse,DesignRank=rank,NOT_A_MODEL=True))
        tab=pd.DataFrame(o);tab.to_csv(args.output/'E3_8_Oracle_Joint_NOT_A_MODEL.csv',index=False,encoding='utf-8-sig');print('[联合事后误差诊断，不是预测成绩]\n'+tab.round(4).to_string(index=False),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--output',type=Path);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--smoke',action='store_true');ap.add_argument('--diagnostic-only',action='store_true');args=ap.parse_args();require(args.threads>0,'threads must be positive');start=time.time()
    args.a_root=args.root/'E3_3a_Enhanced_Physical_Tensor_Results';args.b_root=args.root/'E3_3b_Enhanced_Expert_Benchmark_Results';args.c_root=args.root/'E3_3c_QualityAware_Heterogeneous_Fusion_Results';args.d_root=args.root/'E3_3d_Champion_Fusion_and_Robustness_Results';args.m_root=args.root/'E3_4a_PAMP_MultiPhase_TCN_Results';args.stress_root=args.root/'E3_4b_Compound_Stress_Feature_Results';args.output=args.output or args.root/'E3_8_PAMP_Dynamic_Phenology_Physical_Productivity_Results'
    if args.diagnostic_only:args.output=args.output/'DIAGNOSTIC_ONLY'
    if args.smoke:args.output=args.output/'SMOKE_NOT_FOR_PAPER'
    args.output.mkdir(parents=True,exist_ok=True)
    if args.diagnostic_only:
        df=read_csv(args.a_root/'02_Master_Sample_Keys.csv');require(len(df)==1112 and df.fips.nunique()==218 and not df.sample_key.duplicated().any() and list(df.groupby('year').size())==COUNTS,'sample mismatch');folds={};refs={}
    else:
        df,folds,cm=load(args.c_root,args.a_root);verify_b(args.b_root,df,folds,cm);refs=load_refs(args,df,folds)
    d=load_heading(args.a_root/'E3_3a_heading_aligned_Tensor.npz',df);cal=load_calendar(args.a_root/'E3_3a_calendar_Tensor.npz',df);stress,cols=load_stress(args.stress_root,df,args.a_root)
    yy=df.year.to_numpy();y=df.yield_t_ha.to_numpy(float);G=graphs(df);F,names=compact(d,stress['era_hours_sensitivity'],cols);core=pd.DataFrame(F,columns=['core_'+n for n in names]);t=heading_offsets(cal,df,args.a_root)
    print('[构建] 原始观测物候曲线与生产力代理',flush=True)
    ph,shift,valid,_=build_pheno(cal,t);prod,ctx=productivity(cal,t,shift);spl=spline_features(d)
    geo_cols=[c for c in ctx if any(c.startswith(f'local_{lo}_{hi}_') for lo,hi in [(-45,-15),(-15,10),(10,45)]) and any(c.endswith(s) for s in ['MODIS_modis_evi','S2_s2_ndmi','CLIM_sm_rootzone_mean','CLIM_vpd_mean_kpa_mean'])]
    spatial=spatial_context(df,ctx[geo_cols],G);state=ctx[[c for c in ctx if c.startswith('state_')]];local=ctx[[c for c in ctx if c.startswith('local_')]]
    rawprod=prod[[c for c in prod if '_APAR_' in c and not any(s in c for s in ('_APAR_T_','_APAR_W_','_APAR_VPD_','_APAR_TWV_'))]]
    groups={'Fbase_Compact76':core,'F1_StateWindow':pd.concat([core,state],axis=1), 'F2_LocalWindow':pd.concat([core,local],axis=1),'F2b_LocalPhenology':pd.concat([core,local,ph],axis=1),'F3_APAR':pd.concat([core,rawprod],axis=1),'F4_StressProductivity':pd.concat([core,prod],axis=1),'F5_SpatialRelative':pd.concat([core,spatial],axis=1),'F6_Functional':pd.concat([core,spl],axis=1),'F7_Integrated':pd.concat([core,local,ph,prod,spatial,spl],axis=1)}
    extra=pd.concat([ph,prod,ctx,spatial,spl],axis=1);require(not extra.columns.duplicated().any(),'duplicate feature name')
    pd.concat([df[['sample_key','fips','year','state_alpha']],extra],axis=1).to_csv(args.output/'E3_8_Physical_Features.csv',index=False,encoding='utf-8-sig')
    cov=[dict(Year=yr,Feature=col,Coverage=float(np.isfinite(extra.loc[yy==yr,col]).mean())) for yr in YEARS for col in extra]
    pd.DataFrame(cov).to_csv(args.output/'E3_8_Feature_Coverage_byYear.csv',index=False,encoding='utf-8-sig');pd.concat([df[['sample_key','fips','year','state_alpha']],ph],axis=1).to_csv(args.output/'E3_8_Phenology_Proxies.csv',index=False,encoding='utf-8-sig')
    print(f'[核验] N={len(df)} 县={df.fips.nunique()} | 物候代理支持={valid.sum()}/{len(df)} | 新物理特征={extra.shape[1]} | 功能系数={spl.shape[1]}',flush=True)
    e35={};ref36=None
    if not args.diagnostic_only:
        e35=verify_e35(args,df,folds,refs,G,d,stress,cols);e36root=args.root/'E3_6_PAMP_Analog_Context_Residual_Results';mf36=json.loads((e36root/'Run_manifest.json').read_text(encoding='utf-8'));require(mf36['smoke'] is False and mf36['diagnostic_only'] is False and mf36['years']==YEARS,'need formal E3.6 results')
        ref36=read_csv(e36root/'E3_6_Predictions_AllModels.csv');require(len(ref36)==len(df),'E3.6 incomplete');print('[核验] E3.5 原始专家 OOF 与 ERA Ridge 已复算；E3.6 将逐折核对',flush=True)
    sources=[args.a_root/n for n in ('02_Master_Sample_Keys.csv','01_State_Phenology_Anchors.csv','07_Run_Manifest.json','E3_3a_calendar_Tensor.npz','E3_3a_heading_aligned_Tensor.npz')]+[args.stress_root/n for n in ('Run_manifest.json','Features_strict.csv','Features_era_hours_sensitivity.csv')]
    if e35:
        for root in (args.b_root,args.c_root):sources.extend([root/'Run_manifest.json',*[root/f'fold_{yr}.npz' for yr in YEARS]])
        sources.extend([args.c_root/'E3_3c_Predictions_AllModels.csv',args.c_root/'E3_3c_Inner_OOF.csv',args.d_root/'Run_manifest.json',args.d_root/'E3_3d_Predictions_AllModels.csv',args.m_root/'E3_4a_Run_Manifest.json',args.m_root/'E3_4a_Predictions_AllModels.csv',args.m_root/'E3_4a_Inner_OOF.csv',args.m_root/'E3_4a_Fold_Selection.csv']);sources.extend(sorted((args.m_root/'fold_cache').glob('outer_*.npz')));root=args.root/'E3_5_PAMP_Final_Unified_Optimization_Results';sources.extend([root/'Run_manifest.json',root/'E3_5_Predictions_AllModels.csv',e36root/'Run_manifest.json',e36root/'E3_6_Predictions_AllModels.csv'])
    import importlib.metadata as md
    manifest=dict(source_sha256=sha256_file(Path(__file__)),files={str(p):sha256_file(p) for p in sources},versions={k:md.version(k) for k in ('numpy','pandas','scipy','scikit-learn')},smoke=args.smoke,diagnostic_only=args.diagnostic_only,threads=args.threads,feature_groups={k:list(v.columns) for k,v in groups.items()},notes=['No new data. Fixed candidates; no tuning on outer labels.','LOYO retrospective, not prospective or independent final test.','Canopy timing proxies, not measured heading. >=2 sources or fallback zero.','Productivity heuristic APAR proxy, not biomass; observed-day rate distinct from complete sums.','Same-year spatial context uses unlabeled joint county covariates.','Residual calibration uses fixed-base raw inner OOF; no second-level validation tuning.','PCA/PLS and screening fit only on fit years.','PLS equal row weights; others year-balanced.','Oracle uses test labels; NOT a model.','Only seven year blocks; conditional bootstrap.','Calendar shifts do not extend beyond E3.3a harvest-buffer cutoff; may include bins outside the original heading-aligned grid.','SMAP wetness response and temperature/VPD scalars are prespecified heuristic factors, not calibrated LUE. No verified preharvest operational timing claim.','Upstream E3.3c source signature not reconstructed independently; B/C/MPh cache consistency and E3.5/3.6 prediction formulas are checked.'])
    sig=hashlib.sha256(json.dumps(manifest,sort_keys=True,ensure_ascii=False).encode()).hexdigest();manifest['signature']=sig;(args.output/'Run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    pred=[];meta=[]
    for yr in (YEARS[:1] if args.smoke else YEARS):
        tr=np.flatnonzero(yy!=yr);te=np.flatnonzero(yy==yr);po=prior(df,tr,te);pi=cross_prior(df,tr);w=weights(yy[tr]);r=y[tr]-pi;cache=args.output/f'fold_{yr}.npz'
        if cache.exists():
            with np.load(cache,allow_pickle=False) as z:
                if str(z['signature'])==sig and np.array_equal(z['tr'],tr) and np.array_equal(z['te'],te):
                    O=dict(zip(z['names'].astype(str),z['pred'].T));m=json.loads(str(z['meta']));require(all(np.isfinite(p).all() for p in O.values()),'cache nonfinite');q=df.iloc[te].copy();pred.append(pd.concat([q,pd.DataFrame(O,index=q.index)],axis=1));meta.append(m);print(f'[外层 {yr}] 复用缓存',flush=True);continue
        O={'Prior_EB':po};m=dict(outer_year=yr,train=len(tr),test=len(te),local_proxy_supported=int(valid[te].sum()))
        for name,tab in groups.items():
            X=tab.to_numpy(float);f=functional_expert if name=='F6_Functional' else physical_expert
            p,n=f(X[tr],X[te],r,w,args);O[name]=po+p;m[name+'_features']=int(n)
        O['F7b_PhysicalFamily']=.5*O['F7_Integrated']+.25*O['F6_Functional']+.25*O['F4_StressProductivity']
        if e35:
            bi,bo,ref,strict,X,Z,rr,delta=e35[yr];old=align(ref36[ref36.year==yr],df,te,['Prior_EB','Ref_E35_ERA_Ridge','Analog_ET_Wgeo','Ref_Analog_ETGeo_80_20']);require(np.allclose(old[:,:2],np.column_stack([po,ref]),atol=1e-5,rtol=0),'E3.6 upstream mismatch');require(np.allclose(old[:,3],.8*old[:,1]+.2*old[:,2],atol=1e-8,rtol=0),'E3.6 champion formula mismatch')
            a,_,_=pair_predict(df,F,tr,te,SimpleNamespace(smoke=False,threads=args.threads));ageo=smooth(a[:,1],po,te,G,*FIX_GRAPH);require(np.allclose(ageo,old[:,2],atol=1e-5,rtol=0),'E3.6 analog recomputation mismatch')
            champion=old[:,3];O['F0_Ref_E36_Champion']=champion;O['Ref_E35_ERA_Ridge']=ref;O['Fixed_ChampionFamily']=bo
            O['F8_Champion_Physical90_10']=.9*champion+.1*O['F7b_PhysicalFamily'];O['F8b_Champion_Physical80_20']=.8*champion+.2*O['F7b_PhysicalFamily']
            new=extra.to_numpy(float);XX=np.column_stack([X,new[tr]]);ZZ=np.column_stack([Z,new[te]]);res=y[tr]-bi
            v,sel=fixed_residual(XX,ZZ,res,w,args);m['residual_selected']=int(len(sel));m['residual_new_feature_count']=int(np.sum(sel>=X.shape[1]))
            O['F9_NewPhysical_Ridge']=bo+.5*v;O['F9b_OldNewResidual']=bo+.25*rr+.25*v;O['F9c_ResidualAnalog']=.8*O['F9b_OldNewResidual']+.2*ageo;O['F10_ConservativeFinal']=.5*champion+.4*O['F9c_ResidualAnalog']+.1*O['F7b_PhysicalFamily'];m['reference_recompute_error']=delta
        require(all(len(v)==len(te) and np.isfinite(v).all() for v in O.values()),'nonfinite prediction')
        tmp=cache.with_suffix('.tmp.npz');np.savez_compressed(tmp,signature=sig,tr=tr,te=te,names=np.array(list(O)),pred=np.column_stack(list(O.values())),meta=json.dumps(m));os.replace(tmp,cache)
        q=df.iloc[te].copy();pred.append(pd.concat([q,pd.DataFrame(O,index=q.index)],axis=1));meta.append(m);ks=['F0_Ref_E36_Champion','F7_Integrated','F9c_ResidualAnalog','F10_ConservativeFinal'] if e35 else ['F2_LocalWindow','F4_StressProductivity','F6_Functional','F7_Integrated'];print(f'[外层 {yr}] '+' | '.join(f'{k}={r2_score(y[te],O[k]):.4f}' for k in ks)+f' | elapsed={time.time()-start:.1f}s',flush=True)
    out=pd.concat(pred,ignore_index=True);require(not out.sample_key.duplicated().any() and (args.smoke or len(out)==1112),'output keys');report(out,df,args,meta);print(f'完成: {args.output} | {time.time()-start:.1f}s',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
