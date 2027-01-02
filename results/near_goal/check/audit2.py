"""More separate checks: pictures against the stepped simulator, a second bootstrap, dataset goal pictures."""
import os
from pathlib import Path
REPO=str(Path(__file__).resolve().parents[3]);WORK=os.environ['LEWM_ROOT']+'/neargoal/';DATA=os.environ['LOCAL_DATASET_DIR']+'/datasets/pusht_expert_train.h5'
import sys,re,numpy as np,pandas as pd,h5py,torch,warnings;warnings.filterwarnings('ignore')
sys.argv=['x','none'];exec(open(REPO+'/results/near_goal/check/audit.py').read().split("if part=='data'")[0])
import gymnasium as gym,stable_worldmodel as swm
# (a) the pictures that differ from the stepped simulator
u=gym.make('swm/PushT-v1',render_mode='rgb_array',resolution=224).unwrapped;idx=np.random.default_rng(99).choice(len(sh),400,replace=False);r=[]
for i in idx:
  s=state(i);s[5:]=0;u.reset(seed=1);u._set_state(s);o=u._get_obs();dpos=np.abs(o[:4]-s[:4]).max();dang=abs((o[4]-s[4]+np.pi)%(2*np.pi)-np.pi)
  v=np.hypot(*u.block.velocity)+abs(u.block.angular_velocity);a=u.render().astype(int);r.append((dpos,np.degrees(dang),v,np.abs(a-im[i]).max(),(np.abs(a-im[i]).max(-1)>0).sum()))
q=pd.DataFrame(r,columns=['dpos','dang','vel','maxdiff','npix']);d=q[q.maxdiff>0];print(len(d));print(d.describe().loc[['min','50%','max']].to_string());print('same pics: max velocity',q[q.maxdiff==0].vel.max())
# (b) separate bootstrap (vectorised over goal counts) for the table in RESULTS.md
lv=[2,4,6,8,10,15,20,30,40];pg=pd.read_csv(REPO+'/results/near_goal/per_goal.csv.gz')
B=20000;g=np.random.default_rng(7)
def mat(z,t,f,d):
  x=pg[(pg.run==f'{z}_d100_t{t}')&(pg.factor==f)&(pg.d==d)].set_index('goal')['all'];return x.reindex(range(300)).values
for f,d in(('pusher_pos',6),('pusher_pos',20),('block_pos',2),('block_ang',2)):
  M={z:np.stack([mat(z,t,f,d) for t in range(3)]) for z in('s1','s2','s3','s4')};ok=~np.isnan(M['s4'][0])
  for z in('s3','s2','s1'):
    W=g.multinomial(300,np.ones(300)/300,size=B)[:,ok];a=np.stack([W@M[z][t][ok] for t in range(3)],1)/W.sum(1)[:,None];b=np.stack([W@M['s4'][t][ok] for t in range(3)],1)/W.sum(1)[:,None]
    i=g.integers(3,size=(B,3));j=g.integers(3,size=(B,3));x=np.take_along_axis(a,i,1).mean(1)-np.take_along_axis(b,j,1).mean(1)
    print(f,d,z,round((M[z][:,ok].mean()-M['s4'][:,ok].mean())*100,1),np.round(np.percentile(x,[2.5,97.5])*100,1))
# (c) not the fixed measure: the goal picture taken from the dataset, as in a real evaluation
from torchvision.transforms import v2
mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
GI=torch.stack([(torch.from_numpy(H['pixels'][int(r)]).permute(2,0,1).float()/255-mean)/std for r in goals.row])
G=sh.goal.values;key={}
for i,(a,b,c) in enumerate(zip(G,sh.factor,sh['shift'])): key.setdefault((a,b,c),[]).append(i)
torch.set_num_threads(4)
for z in('s4','s3','s2','s1'):
  L={f:[] for f in('block_pos','block_ang','pusher_pos')};
  for t in range(3):
    m=swm.wm.utils.load_pretrained(f'{z}_d100_t{t}/weights_final.pt').eval()
    with torch.inference_mode(): R=torch.cat([m.encode({'pixels':GI[k:k+50,None]})['emb'][:,0] for k in range(0,300,50)]).numpy().astype(float)
    E=np.load(D+f'emb_{z}_d100_t{t}.npy').astype(float);c=((E-R[G])**2).sum(1)
    for f in L: L[f].append([np.mean([(c[key[g,f,d]][:,None]>c[key[g,f,d/2]][None]).mean() for g in range(300) if (g,f,d) in key and (g,f,d/2) in key]) for d in lv])
  for f in L: y=np.mean(L[f],0);print('dataset goal picture',z,f,np.round(y*100,1),'limit',next((d for d,x in zip(lv,y) if x>=.9),None))
