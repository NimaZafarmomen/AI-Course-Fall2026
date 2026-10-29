"""Download Qwen snapshots before entering a network-restricted GPU node."""
import argparse
from .infer import MODELS


def main():
    from huggingface_hub import snapshot_download
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model',choices=['3b','7b','both'],default='both')
    p.add_argument('--revision',default='main'); a=p.parse_args()
    for name in MODELS if a.model=='both' else [a.model]:
        path=snapshot_download(MODELS[name],revision=a.revision,
                  allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])
        print(f'{name}: {path}')


if __name__=='__main__': main()
