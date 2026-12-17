import os
os.chdir('/content/lewm-experiments')
from pathlib import Path
import pandas as pd,sys,os,json,hashlib
root=Path('/content/lewm-experiments')
sys.path.insert(0,str(root))
from lewm_harness.failures import compare_with_hand_labels,RULES
r=root/'results'
dest=r/'review_dec16'
dest.mkdir(exist_ok=True)
(dest/'frozen_rules.py').write_bytes((root/'lewm_harness/failures.py').read_bytes())
print(RULES)
rows=[]
for seed in [42,43,44]:
    for p in ['cem','cem_rate_matched']:
        df=pd.read_csv(r/f'eval/released__{p}__e{seed}/episodes.csv')
        assert len(df)==150 and df.episode.is_unique and df.success.equals(df.success_evaluator)
        if p=='cem': base=df
        assert base[['episode','dataset_episode','start_step']].equals(df[['episode','dataset_episode','start_step']])
        rows.append(dict(seed=seed,planner=p,wins=df.success.sum(),block=df.block_only_success.sum(),gained=(df.success&~base.success).sum(),lost=(base.success&~df.success).sum(),**df.failure_type.value_counts().to_dict()))
        if seed==42 and p=='cem':
            hand=pd.read_csv(r/'hand_labels_seed42.csv')
            m=compare_with_hand_labels(df,hand)
            m.to_csv(dest/'agreement.csv',index=False)
            print('failed',df.loc[~df.success,'episode'].tolist())
            print(m[['episode','hand_label','failure_type','agrees']].to_string(index=False))
summary=pd.DataFrame(rows).fillna(0)
summary.to_csv(dest/'comparison.csv',index=False)
print(summary.to_string(index=False))
print(json.loads((root/'configs/split/pusht_split.json').read_text()).keys())
print(os.getenv('LEWM_ROOT'))