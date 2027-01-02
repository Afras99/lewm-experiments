# Recount of the near-goal curves with plain loops; does not use lewm_harness.neargoal.
import os
from pathlib import Path
REPO=str(Path(__file__).resolve().parents[3]);WORK=os.environ['LEWM_ROOT']+'/neargoal/';DATA=os.environ['LOCAL_DATASET_DIR']+'/datasets/pusht_expert_train.h5'
import numpy as np,pandas as pd,json
D=WORK;s=pd.read_csv(D+'shifts.csv');G=s.goal.values;F=s.factor.values;S=s['shift'].values;K=s.direction.values
lv=[2,4,6,8,10,15,20,30,40];cur=pd.read_csv(REPO+'/results/near_goal/curves.csv')
idx={}
for i in range(len(s)): idx.setdefault((G[i],F[i],S[i]),[]).append(i)
out={}
for z in 's4','s3','s2','s1':
  for t in 0,1,2:
    e=np.load(f'{D}emb_{z}_d100_t{t}.npy').astype(float);g0={G[i]:e[i] for i in np.where(F=='goal')[0]}
    c=np.array([np.dot(e[i]-g0[G[i]],e[i]-g0[G[i]]) for i in range(len(s))])
    for f in 'block_pos','block_ang','pusher_pos':
      r=[]
      for d in lv:
        v=[]
        for g in range(300):
          a,b=idx.get((g,f,d)),idx.get((g,f,d/2))
          if a and b: v.append(np.mean([c[i]>c[j] for i in a for j in b]))
        r.append(np.mean(v))
      out[z,t,f]=np.array(r)
mx=0
for z in 's4','s3','s2','s1':
  for f in 'block_pos','block_ang','pusher_pos':
    m=np.mean([out[z,t,f] for t in range(3)],0);q=cur[(cur['measure']=='all')&(cur['size']==z)&(cur.factor==f)].correct.values
    mx=max(mx,abs(m-q).max())
    print(z,f,'mean',np.round(m*100,1),'limits per seed',[next((d for d,x in zip(lv,out[z,t,f]) if x>=.9),None) for t in range(3)])
print('max abs diff vs curves.csv',mx)
for t in range(3): print('t',t,'S2-S4 pusher',np.round((out['s2',t,'pusher_pos']-out['s4',t,'pusher_pos'])*100,1))
c=cur[(cur['size']!='s4')];c=c[c.d.isin([2,6,10,20])];print((c.assign(**{k:(c[k]*100).round(1) for k in('correct','lo','hi','minus_s4','diff_lo','diff_hi')})[['measure','size','factor','d','correct','minus_s4','diff_lo','diff_hi']]).to_string())
