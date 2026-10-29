"""Public-source downloaders. Run as python -m wildfire.download --help."""
from __future__ import annotations
import argparse
import csv
import json
import pickle
import re
import shutil
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from .common import sha256_file, write_json

FIGLIB_BASE = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/"
PYRO_VIDEO_ID = "1ME7H-HTyy9buRxOoNZrPtkw9yXbxVR5r"
PYRO_README_ID = "1r_XY4HtROA0tIRpu3Jo11MCKPXnAq4tJ"
METADATA_COMMIT = '7d0ca054af74767600e5f79ef5b741cc1a32a7b9'
METADATA_SHA256 = 'c3465c121669b0f92426451799140b0d30bc7caf7512aff9326fefa698ecb1a6'
METADATA_URL = ('https://gitlab.nrp-nautilus.io/anshumand/pytorch-lightning-smoke-detection/-/raw/'
                + METADATA_COMMIT + '/data/metadata.pkl')


class MetadataReader(pickle.Unpickler):
    """Only the NumPy numeric constructors present in the pinned author file."""
    def find_class(self, module, name):
        import numpy as np
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name in ('scalar','_reconstruct'):
            import importlib
            multiarray = importlib.import_module('numpy._core.multiarray' if hasattr(np,'_core') else 'numpy.core.multiarray')
            return getattr(multiarray,name)
        if module=='numpy' and name in ('dtype','ndarray'):
            return getattr(np,name)
        raise pickle.UnpicklingError(f'Unapproved metadata constructor: {module}.{name}')


def metadata(out):
    out=Path(out)
    path=fetch(METADATA_URL,out/'author_metadata.pkl')
    if sha256_file(path)!=METADATA_SHA256:
        raise ValueError('Author metadata checksum mismatch; do not deserialize changed content')
    with path.open('rb') as stream:
        value=MetadataReader(stream).load()
    result={'source':METADATA_URL,'sha256':METADATA_SHA256,
            'bbox_labels':{k:[[float(z) for z in box] for box in v] for k,v in value['bbox_labels'].items()},
            'fire_to_images':value['fire_to_images']}
    for key in ('night_fires','mislabeled_fires','monochrome_fires','omit_mislabeled'):
        result[key]=list(value.get(key,[]))
    if len(result['bbox_labels'])!=5046 or len(result['fire_to_images'])!=315:
        raise ValueError('Unexpected original metadata counts')
    write_json(out/'metadata.json',result)
    print('Original annotations verified: 5046 box-annotated images; 315 camera sequences.',flush=True)
    return result


def fetch(url, dest):
    """Atomic downloads; retry failures. Existing complete files are reused."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "WildfireResearchBaseline/1.0"})
            with urllib.request.urlopen(req, timeout=90) as src, tmp.open("wb") as out:
                total = src.headers.get("Content-Length")
                shutil.copyfileobj(src, out, 1024 * 1024)
            if total and tmp.stat().st_size != int(total):
                raise IOError("Incomplete download")
            tmp.replace(dest)
            return dest
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        if tag == "a" and dict(attrs).get("href"):
            self.links.append(dict(attrs)["href"])


def links(path):
    parser = Links(); parser.feed(Path(path).read_text())
    return parser.links


def safe_extract(archive, dest):
    """Extract regular files/directories only, rejecting traversal and links."""
    archive, dest = Path(archive), Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    def target(name):
        p = (dest / name).resolve()
        if not p.is_relative_to(dest):
            raise ValueError(f"Unsafe archive path: {name}")
        return p
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as src:
            for member in src.infolist():
                p = target(member.filename)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive symlinks are not supported")
                if member.is_dir():
                    p.mkdir(parents=True, exist_ok=True); continue
                p.parent.mkdir(parents=True, exist_ok=True)
                with src.open(member) as inp, p.open("wb") as out:
                    shutil.copyfileobj(inp, out)
    else:
        with tarfile.open(archive) as src:
            for member in src:
                p = target(member.name)
                if member.isdir():
                    p.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with src.extractfile(member) as inp, p.open("wb") as out:
                        shutil.copyfileobj(inp, out)
                else:
                    raise ValueError(f"Unsupported archive member: {member.name}")


def figlib(args):
    out = Path(args.out)
    index = fetch(FIGLIB_BASE + "Tar/index.html", out / "catalog_tar.html")
    label_base = FIGLIB_BASE + "Miscellaneous/Labels/HPWREN-BB/CSV/"
    label_links = []
    if args.auxiliary_csv or args.annotated_only:
        label_index = fetch(label_base + "index.html", out / "catalog_labels.html")
        label_links = [x for x in links(label_index) if x.endswith(".csv")]
        for href in label_links:
            fetch(urllib.parse.urljoin(label_base, href), out / "labels_csv" / Path(href).name)
    archives = [x for x in links(index) if x.endswith(".tgz")]
    original=metadata(out)
    if args.scope=='paper315':
        sequences=set(original['fire_to_images'])
        archives=[x for x in archives if Path(x).stem in sequences]
    elif args.scope=='annotated':
        sequences={x.split('/')[0] for x in original['bbox_labels']}
        archives=[x for x in archives if Path(x).stem in sequences]
    if args.annotated_only:
        available = {Path(x).stem for x in label_links}
        archives = [x for x in archives if Path(x).stem in available]
    if args.max_sequences:
        archives = archives[:args.max_sequences]
    write_json(out / "download_plan.json", {"source": FIGLIB_BASE, "sequences": archives,
               "catalog_sequence_count": len([x for x in links(index) if x.endswith('.tgz')]),
               "csv_annotation_sequences_downloaded": len(label_links), "catalog_fetched_at": time.time()})
    if args.catalog_only:
        print(f"Catalog and original metadata saved to {out}. No images downloaded."); return
    for i, href in enumerate(archives, 1):
        print(f"FIgLib sequence {i}/{len(archives)}: {href}", flush=True)
        archive = fetch(urllib.parse.urljoin(FIGLIB_BASE + "Tar/", href), out / "archives" / Path(href).name)
        marker = out / "archives" / (Path(href).name + ".extracted.json")
        if not marker.exists():
            safe_extract(archive, out / "images")
            write_json(marker, {"sha256": sha256_file(archive)})


def pyronear(args):
    import gdown
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    archive = out / "pyronear2025.zip"
    if not zipfile.is_zipfile(archive):
        result = gdown.download(id=PYRO_VIDEO_ID, output=str(archive), quiet=False, resume=True)
        if not result or not zipfile.is_zipfile(archive):
            raise RuntimeError("Drive download failed. Use the author Drive link in README and place pyronear2025.zip here.")
    marker = out / "extraction.json"
    if not marker.exists():
        safe_extract(archive, out / "extracted")
        write_json(marker, {"author_repository": "https://github.com/joseg20/wildfires2025",
                           "file_id": PYRO_VIDEO_ID, "sha256": sha256_file(archive),
                           "downloaded_at": time.time(), "annotation_release": "author public Drive snapshot"})
    print(f"PyroNear author archive ready: {out / 'extracted'}")


def prompts(args):
    """Extract the two paper prompts from the publisher PDF; do not paraphrase."""
    from pypdf import PdfReader
    out = Path(args.out)
    pdf = Path(args.pdf) if args.pdf else fetch("https://arxiv.org/pdf/2512.11215v1", out / "smokebench_v1.pdf")
    pages = PdfReader(pdf).pages
    page = next(p.extract_text() for p in pages if "4.3. Prompting Design" in p.extract_text())
    cls_start = page.index("Please look at this image.")
    cls_end = page.index("Tile-based Smoke Localization", cls_start)
    det_start = page.index("Detect all smoke")
    det_end = page.index("In practice,", det_start)
    def clean(s):
        s = re.sub(r"(?<=\w)-\s*\n(?=\w)", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        s = re.sub(r"\breturn(?=True|F\s*alse)", "return ", s)
        s = re.sub(r"\bF\s+alse\b", "False", s)
        s = re.sub(r"([xy])\s+([12])", r"\1\2", s)
        return s
    classification_prompt, detection_prompt = clean(page[cls_start:cls_end]), clean(page[det_start:det_end])
    if len(classification_prompt) not in range(140, 230) or len(detection_prompt) not in range(150, 280):
        raise ValueError("PDF extraction changed; inspect page 5 before proceeding")
    import hashlib
    expected = ['b58f216650012fc43b59378e2c27e7b20d0b3a758ed009fa984785d360fba6f4',
                '7407b4183ca2434650ea3e6a326513b0b5642503649cf5179296413023eb0708']
    for value, checksum in zip([classification_prompt,detection_prompt],expected):
        if hashlib.sha256(value.encode()).hexdigest()!=checksum:
            raise ValueError('Extracted prompt differs from the verified v1 text; inspect PDF page 5. No fallback prompt was used.')
    native = ('Locate every visible smoke plume. Return only a JSON array of objects, each with '
              '"bbox_2d": [x1, y1, x2, y2] and "label": "smoke". '
              'Use absolute pixel coordinates in the image supplied to the model. '
              'The coordinates are the top-left and bottom-right corners. '
              'If there is no visible smoke, return [].')
    payload = {"source": "https://arxiv.org/pdf/2512.11215v1", "pdf_sha256": sha256_file(pdf),
               "page": 5, "normalization": "Line wrapping, line-break hyphens, PDF word spacing, plain-text subscripts only",
               "classification": classification_prompt, "smokebench": detection_prompt, "native": native,
               "native_note": "Project prompt using Qwen2.5-VL's documented schema; not an official smoke-specific prompt."}
    write_json(out / "prompts.json", payload)
    print(f"Extracted prompts: {out / 'prompts.json'}; inspect once against PDF page 5.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("figlib"); f.add_argument("--out", default="data/figlib")
    f.add_argument("--catalog-only", action="store_true"); f.add_argument("--annotated-only", action="store_true")
    f.add_argument("--auxiliary-csv", action="store_true", help="Also download optional public HPWREN CSVs; default uses original SmokeyNet metadata")
    f.add_argument('--scope',choices=['annotated','paper315','current'],default='annotated',help='Default: original sequences with box labels. paper315 downloads the full original release; current downloads the current archive.')
    f.add_argument("--max-sequences", type=int, default=0); f.set_defaults(fn=figlib)
    f = sp.add_parser("pyronear"); f.add_argument("--out", default="data/pyronear"); f.set_defaults(fn=pyronear)
    f = sp.add_parser('metadata'); f.add_argument('--out',default='data/figlib'); f.set_defaults(fn=lambda a: metadata(a.out))
    f = sp.add_parser("prompts"); f.add_argument("--out", default="data/prompts"); f.add_argument("--pdf"); f.set_defaults(fn=prompts)
    f = sp.add_parser("extract"); f.add_argument("archive"); f.add_argument("out")
    f.set_defaults(fn=lambda a: safe_extract(a.archive, a.out))
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
