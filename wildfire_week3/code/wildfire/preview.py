"""Visual QA: green ground-truth and red predicted boxes, in original pixels."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from .common import read_jsonl, smoke_bin


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',required=True)
    p.add_argument('--run'); p.add_argument('--out',default='reports/overlays'); p.add_argument('--n',type=int,default=12)
    a=p.parse_args(); rows=read_jsonl(a.manifest)
    pred={(r['image_id'],r['task']):r for r in read_jsonl(Path(a.run)/'predictions.jsonl')} if a.run else {}
    if a.run:
        rows=[r for r in rows if all((r['image_id'],task) in pred for task in ('smokebench','native'))]
        if not rows:
            raise ValueError('No images with both prompt outputs are available in this run yet')
    # Interleave bins rather than selecting only large/easy smoke images.
    grouped={}
    for r in rows: grouped.setdefault(smoke_bin(r),[]).append(r)
    chosen=[]
    while len(chosen)<a.n and any(grouped.values()):
        for group in grouped.values():
            if group and len(chosen)<a.n: chosen.append(group.pop(0))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(chosen):
        panels=[]
        for task in ('smokebench','native') if a.run else ('ground_truth',):
            with Image.open(r['image_path']) as src: im=src.convert('RGB')
            d=ImageDraw.Draw(im)
            for b in r['boxes']: d.rectangle(b,outline='lime',width=max(2,im.width//500))
            prediction=pred.get((r['image_id'],task))
            if prediction:
                for b in prediction.get('boxes_original_pixels',[]): d.rectangle(b,outline='red',width=max(2,im.width//600))
            im.thumbnail((800,600))
            panel=Image.new('RGB',(800,im.height+65),'#101722');panel.paste(im,(0,65))
            ImageDraw.Draw(panel).text((12,8),f"{task} | {smoke_bin(r)} | green=GT, red=prediction\n{r['sequence_id'][:85]}",fill='white')
            panels.append(panel)
        canvas=Image.new('RGB',(800*len(panels),max(p.height for p in panels)),'#101722')
        for j,panel in enumerate(panels): canvas.paste(panel,(800*j,0))
        canvas.save(out/f'{i+1:03d}.jpg',quality=93)
    print(f'{len(chosen)} visual checks written to {out}')


if __name__=='__main__': main()
