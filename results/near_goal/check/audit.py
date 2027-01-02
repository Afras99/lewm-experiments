"""Separate check of the near-goal test. Does NOT import lewm_harness.neargoal.Usage: audit.py data|render|pixels|cost <run_id>, with the environment of lewm.py."""
import os
from pathlib import Path
REPO=str(Path(__file__).resolve().parents[3]);WORK=os.environ['LEWM_ROOT']+'/neargoal/';DATA=os.environ['LOCAL_DATASET_DIR']+'/datasets/pusht_expert_train.h5'
import sys,os,json,numpy as np,pandas as pd,h5py,torch,warnings;warnings.filterwarnings('ignore')
UP=REPO+'/third_party/le-wm';sys.path.insert(0,UP)
D=WORK;H=h5py.File(DATA)
goals=pd.read_csv(D+'goals.csv');sh=pd.read_csv(D+'shifts.csv');im=h5py.File(D+'images.h5')['images'];rng=np.random.default_rng(99)
part=sys.argv[1]
def state(i):
  r=sh.iloc[i];g=goals.iloc[int(r.goal)];s=H['state'][int(g.row)].astype(float);d=r['shift'];k=int(r.direction)
  if r.factor=='block_ang': s[4]+=np.radians(d)*(1,-1)[k]
  elif r.factor!='goal':
    j=0 if r.factor=='pusher_pos' else 2;s[j]+=d*np.cos(np.pi*k/4);s[j+1]+=d*np.sin(np.pi*k/4)
  return s
if part=='data':
  sp=json.load(open(REPO+'/configs/split/pusht_split.json'));v=set(sp['val_episodes'])
  print('300 distinct val episodes',goals.episode.nunique()==300,set(goals.episode)<=v,'| in 25% subset',len(set(goals.episode)&set(sp['d025_episodes'])))
  print('rows point at episode/step',all(H['episode_idx'][r]==e and H['step_idx'][r]==s for r,e,s in zip(goals.row,goals.episode,goals.step)),'step>=25',goals.step.min(), 'last step ok',all(s<H['ep_len'][e] for e,s in zip(goals.episode,goals.step)))
  print('rows',len(sh),len(im),'dup conditions',sh.duplicated().sum(),'goal rows',(sh.factor=='goal').sum())
if part=='render':
  # official simulator path: a new env reset to the state (this steps physics once, 0.01 s), against the saved picture
  import gymnasium as gym,stable_worldmodel
  env=gym.make('swm/PushT-v1',render_mode='rgb_array',resolution=224) if True else None
  u=env.unwrapped;idx=rng.choice(len(sh),400,replace=False);eq=0;df=[];moved=[]
  for i in idx:
    s=state(i);s[5:]=0
    u.reset(seed=1);u._set_state(s);o=u._get_obs();m=np.abs(o[:4]-s[:4]).max();moved.append(m);a=u.render().astype(int);df.append((np.abs(a-im[i]).max(-1)>0).mean())
  df=np.array(df);moved=np.array(moved);still=moved<1e-6
  print('states not moved by the physics step:',still.sum(),'of',len(idx),'identical pictures among them:',(df[still]==0).sum());print('moved ones: max move',moved.max().round(2),'mean share of pixels differing',df[~still].mean() if (~still).any() else 0)
if part=='pixels':
  # measure the shift from the saved pixels alone
  blue=np.array([65,105,225.]);gray=np.array([119,136,153.])
  ref={}
  def cen(a,which):
    a=a.astype(float);R,G,B=a[...,0],a[...,1],a[...,2]
    w=((B-R)>90)&(B>150) if which=='p' else (abs(R-145)<45)&(abs(G-160)<45)&(abs(B-182)<45)&(B-R>12)&(B-R<60)
    y,x=np.nonzero(w);return x,y
  gi={int(g):i for i,g in zip(np.where(sh.factor=='goal')[0],sh.goal[sh.factor=='goal'])}
  res=[]
  for i in np.sort(rng.choice(np.where(sh.factor!='goal')[0],2500,replace=False)):
    r=sh.iloc[i];a=im[i];b=im[gi[int(r.goal)]];w='p' if r.factor=='pusher_pos' else 'b';o='b' if w=='p' else 'p'
    (x,y),(x0,y0)=cen(a,w),cen(b,w);(u,v),(u0,v0)=cen(a,o),cen(b,o);k=512/224
    dx,dy=(x.mean()-x0.mean())*k,(y.mean()-y0.mean())*k;other=np.hypot(u.mean()-u0.mean(),v.mean()-v0.mean())*k
    if r.factor=='block_ang':
      t=lambda x,y:0.5*np.arctan2(2*np.cov(x,y)[0,1],np.var(x)-np.var(y));e=(np.degrees(t(x,y)-t(x0,y0))+90)%180-90;want=r['shift']*(1,-1)[int(r.direction)]
      res.append((r.factor,r['shift'],abs(e-want),other))
    else:
      want=r['shift']*np.array([np.cos(np.pi*r.direction/4),np.sin(np.pi*r.direction/4)]);res.append((r.factor,r['shift'],np.hypot(dx-want[0],dy-want[1]),other))
  q=pd.DataFrame(res,columns=['f','d','err','other_body_moved']);print(q.groupby('f')[['err','other_body_moved']].describe(percentiles=[.5,.95]).T.round(2).to_string())
if part=='cost':
  import stable_worldmodel as swm;from torchvision.transforms import v2
  run=sys.argv[2];E=np.load(D+f'emb_{run}.npy');torch.set_num_threads(1)
  m=swm.wm.utils.load_pretrained(run+'/weights_final.pt').eval()
  ix=np.sort(rng.choice(np.where(sh.factor!='goal')[0],24,replace=False));gi={int(g):i for i,g in zip(np.where(sh.factor=='goal')[0],sh.goal[sh.factor=='goal'])}
  mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
  T=lambda a:(torch.from_numpy(a).permute(2,0,1).float()/255-mean)/std
  c_me=[];c_pl=[];de=[]
  with torch.inference_mode():
    for i in ix:
      g=gi[int(sh.goal[i])];x=T(im[i]);y=T(im[g]);e=m.encode({'pixels':x[None,None]})['emb'];de.append(float(np.abs(e[0,0].numpy()-E[i]).max()))
      m.rollout=lambda info,acts:{**info,'predicted_emb':e[:,None]}      # the last "predicted" state is the encoded shifted state
      info={'pixels':x[None,None,None],'goal':y[None,None,None],'action':torch.zeros(1,1,1,10)}
      c_pl.append(float(type(m).get_cost(m,info,torch.zeros(1,1,5,10)).reshape(-1)[0]));c_me.append(float(((E[i].astype(float)-E[g])**2).sum()))
  c_me,c_pl=np.array(c_me),np.array(c_pl);print(run,'max emb diff',max(de),'max rel cost diff planner vs mine',np.abs(c_me/c_pl-1).max(),'training mode',m.training)
