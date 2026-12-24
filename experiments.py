"""Batch execution for the paper experiments. Each run has an isolated output."""
import argparse
from pathlib import Path
import subprocess
import sys
from paper import GRID, METHODS, VARIANTS
from audit_curves import audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite',choices=['fixed','curves','ablation','grid','control'])
    p.add_argument('--data-root',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--queries',type=Path,help='Flat directory of historical Table VI selection CSVs')
    p.add_argument('--skip-profile-inputs',action='store_true')
    a = p.parse_args()
    if a.queries and a.suite!='curves':
        p.error('--queries is only used by curves')
    root = a.output
    root.mkdir(parents=True,exist_ok=False)
    def launch(mode,out,*args):
        cmd = [sys.executable,str(Path(__file__).with_name('paper.py')),mode,
               '--output',str(out),'--data-root',str(a.data_root),'--dataset',ds,
               '--device',a.device,*map(str,args)]
        if a.skip_profile_inputs:
            cmd.append('--skip-profile-inputs')
        subprocess.run(cmd,check=True)
    for ds in ('Augsburg','Berlin'):
        if a.suite=='ablation' and ds=='Augsburg':
            for variant in VARIANTS:
                launch('fixed',root/variant,'--variant',variant)
        if a.suite=='fixed':
            for method in METHODS:
                launch('fixed',root/ds/method,'--method',method)
        for seed in range(3):
            if a.suite=='grid':
                for idx in range(len(GRID)):
                    launch('fixed',root/f'{ds}_{seed}_{idx}','--grid',idx,'--seed',seed)
            if a.suite=='control':
                launch('control',root/f'{ds}_{seed}','--seed',seed,'--method','random')
            if a.suite=='curves':
                for method in ('random','cmis'):
                    key = f'{ds}_{method}_{seed}'
                    src = a.queries or root/'queries'
                    args = ['--seed',seed,'--method',method]
                    if not a.queries:
                        gen = root/'selection'/key
                        launch('generate',gen,*args)
                        src.mkdir(exist_ok=True)
                        for path in gen.glob('selection*.csv'):
                            (src/path.name).write_bytes(path.read_bytes())
                    launch('replay',root/key,'--queries',src,*args)
    if a.suite=='curves':
        audit(a.data_root,src,root,root/'summary.csv')


if __name__=='__main__':
    main()
