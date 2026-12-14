#!/usr/bin/env python3
"""Compare deterministic AMDI, learned-AMDI, and VAMPyR regional localization."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tools.results_archive import ensure_results, experiment_output
from amdi.haar import refinement_level_map
from amdi.synthetic import add_gaussian_noise,four_region_image
from amdi.vampyr_adapter import adaptive_project,end_node_table,tree_summary
from learned_amdi.config import RewardConfig
from learned_amdi.evaluation import load_policy
from learned_amdi.io import ensure_dir,write_csv,write_json
from learned_amdi.runner import collect_trajectory,run_deterministic_trajectory
from learned_amdi.training import build_backend,make_reference

def f(r):
 x,y=float(r[0]),float(r[1])
 if x<0.5 and y<0.5:return 0.25
 if x>=0.5 and y<0.5:return 0.15+0.7*(x-0.5)/0.5
 if x<0.5 and y>=0.5:return 0.9 if ((x-0.25)**2+(y-0.75)**2)<=0.12**2 else 0.15
 return float(np.clip(0.5+0.28*np.sin(18*np.pi*x)*np.sin(18*np.pi*y),0,1))

def rname(x,y):
 if x<0.5 and y<0.5:return 'constant'
 if x>=0.5 and y<0.5:return 'gradient'
 if x<0.5 and y>=0.5:return 'edge'
 return 'texture'

def means(levels):
 n=levels.shape[0]; regs={'constant':(slice(0,n//2),slice(0,n//2)),'gradient':(slice(0,n//2),slice(n//2,n)),'edge':(slice(n//2,n),slice(0,n//2)),'texture':(slice(n//2,n),slice(n//2,n))}
 return {k:(float(levels[s].mean()),int(levels[s].max())) for k,s in regs.items()}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',default=str(ROOT/'checkpoints'/'selected'/'best_policy.pt')); ap.add_argument('--vampyr-precision',type=float,default=1e-3); ap.add_argument('--vampyr-max-depth',type=int,default=8); ap.add_argument('--device',default='cpu')
 ap.add_argument('--outdir', type=Path, default=experiment_output(ROOT, "10_vampyr_localization_crosscheck"))
 ap.add_argument('--vampyr-source', choices=('auto','required','archived'), default='required')
 a=ap.parse_args(); device=torch.device(a.device)
 actor,critic,scales,cfg=load_policy(a.checkpoint,device); n=int(cfg['data']['train_n']); sigma=float(cfg['data']['noise_sigma']); steps=int(cfg['training']['n_steps']); truth=four_region_image(n); noisy=add_gaussian_noise(truth,sigma,seed=137); b0=build_backend(noisy,cfg); ref=make_reference(noisy,b0,steps)
 b1=build_backend(noisy,cfg); run_deterministic_trajectory(b1,ref,steps,'baseline'); m1=means(refinement_level_map(b1.tree,truth.shape))
 b2=build_backend(noisy,cfg); collect_trajectory(b2,ref,actor,critic,scales,RewardConfig(**cfg['reward']),steps,device,True); m2=means(refinement_level_map(b2.tree,truth.shape))
 out=ensure_dir(a.outdir)
 source = a.vampyr_source
 if source != 'archived':
  try:
   from vampyr import vampyr2d
  except ImportError:
   if source == 'required':
    raise
   source = 'archived'
 if source == 'archived':
  if a.vampyr_precision != 1e-3 or a.vampyr_max_depth != 8:
   raise ValueError('The archived projection uses precision 0.001 and maximum depth 8.')
  ensure_results(ROOT)
  records = ROOT / 'results' / 'validation'
  with (records / 'vampyr_localization.csv').open(newline='') as handle:
   levels = {row['region']: (float(row['vampyr_mean_effective_level']),
                             float(row['vampyr_max_effective_level'])) for row in csv.DictReader(handle)}
  summary = json.loads((records / 'vampyr_tree_summary.json').read_text())
  print('Using the archived VAMPyR projection; both AMDI localization profiles were recomputed.')
 else:
  vt = adaptive_project(f, dim=2, order=5, precision=a.vampyr_precision, max_depth=a.vampyr_max_depth)
  vreg = {name: [] for name in m1}
  for row in end_node_table(vt):
   x,y=row['center'][:2]; lo=np.asarray(row['lower'][:2]); hi=np.asarray(row['upper'][:2])
   area=max(float(np.prod(hi-lo)),1e-300); vreg[rname(x,y)].append(-0.5*np.log2(area))
  levels = {name: (float(np.mean(values)), float(np.max(values))) for name, values in vreg.items()}
  summary = tree_summary(vt)
  source = 'computed'
 write_json(out/'localization_source.json', {'vampyr': source, 'amdi': 'computed', 'learned_amdi': 'computed'})
 rows=[]
 for name in m1:
  rows.append({'region':name,'amdi_mean_level':m1[name][0],'amdi_max_level':m1[name][1],'learned_mean_level':m2[name][0],'learned_max_level':m2[name][1],'vampyr_mean_effective_level':levels[name][0],'vampyr_max_effective_level':levels[name][1]})
 write_csv(out/'regional_localization.csv',rows); write_json(out/'vampyr_tree_summary.json',summary); print(rows)
if __name__=='__main__': main()
