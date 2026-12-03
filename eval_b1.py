"""B1/static/gate检查点的架构感知评测；其余参数沿用eval_robust.py。"""
import argparse
import sys
import torch
import eval_robust as evaluator
from rgbt.b3_modules import ARMS, attach_variant, gate_architecture_from_run
from rgbt.model import build_model


def main():
    if any(x in sys.argv for x in ('-h','--help')):
        evaluator.main();return
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--checkpoint',required=True)
    args,_=p.parse_known_args()
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    run=checkpoint.get('run',{})
    arm=run.get('arm')
    if arm not in ARMS:raise ValueError('检查点没有合法B1/M1_static/M1_gate元信息；原B0仍使用eval_robust.py')
    seed=run['config']['seed']
    gate_architecture=gate_architecture_from_run(run)
    del checkpoint
    def build(classes):
        return attach_variant(build_model(classes),arm,seed,gate_architecture=gate_architecture)
    evaluator.build_model=build
    print(f'Checkpoint architecture: {arm}, gate={gate_architecture}',flush=True)
    evaluator.main()


if __name__=='__main__':main()
