"""Evaluate trusted archived SGFF weights on the disjoint test coordinates."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from model import PatchDataset, SARGuidedFusionCNN, evaluate
from data import load_scene
from cmis_al import make_active_learning_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--dataset',choices=['Augsburg','Berlin'],required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cpu')
    p.add_argument('--reference-cm',type=Path)
    p.add_argument('weights',type=Path,nargs='+')
    a = p.parse_args()
    torch.set_num_threads(4)
    h,s,tr,te = load_scene(a.data_root,a.dataset)
    gt = np.maximum(tr,te)
    k = int(gt.max())
    _,_,test = make_active_learning_split(tr,te,gt,seed=a.seed,pool_ratio=.3)
    loader = DataLoader(PatchDataset(h,s,test,gt[tuple(test.T)]-1,7),batch_size=256)
    model = SARGuidedFusionCNN(h.shape[-1],s.shape[-1],k).to(a.device)
    for path in a.weights:
        state = torch.load(path,map_location=a.device,weights_only=True)
        if state['head.weight'].shape[0]!=k:
            raise ValueError(f'Wrong number of classes in {path}')
        model.load_state_dict({key:v for key,v in state.items()
                               if not key.endswith(('total_ops','total_params'))})
        oa,aa,kap,cm,_ = evaluate(model,loader,a.device,k)
        match = None if not a.reference_cm else np.array_equal(cm,np.loadtxt(a.reference_cm,delimiter=','))
        print(path,oa*100,aa*100,kap*100,'matrix match:',match,flush=True)


if __name__=='__main__':
    main()
