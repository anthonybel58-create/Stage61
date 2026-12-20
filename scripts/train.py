"""Opt-in miniature original MAPPO update. Each run starts from Stage 60."""
import argparse
from scripts.simulate import directory,torch
from src.training import train

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['base','credit','replan','compress','all'],default='base')
    p.add_argument('--weight',choices=[11,29],type=int,default=11)
    p.add_argument('--updates',type=int,default=1)
    p.add_argument('--episodes',type=int,default=2)
    a=p.parse_args()
    if min(a.updates,a.episodes)<1:
        p.error('updates and episodes must be positive')
    torch.set_num_threads(1)
    out=directory()
    print(out)
    train(a.mode,a.weight,out,a.updates,a.episodes)

