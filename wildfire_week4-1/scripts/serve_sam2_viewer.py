"""Serve the local SAM2 comparison viewer. No third-party packages required."""
import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

WEEK = Path(__file__).resolve().parents[1]


def load_sequences(output):
    sequences = []
    for path in sorted(output.glob('*/frames.jsonl')):
        completion = path.parent / 'completion.json'
        if not completion.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        seeds = [row for row in rows if row['label_source'] == 'sam2_seed_mask']
        if len(seeds) != 1:
            raise ValueError(f'Expected one seed frame in {path}')
        def frame(row):
            filename = row['image_id'].rsplit('/', 1)[1]
            return dict(filename=filename, minutes=row['minutes_since_visible_plume'],
                        confidence=row['confidence'], accepted=row['accepted'],
                        reason=row['stop_reason'],
                        image=f'/images/{quote(path.parent.name, safe="")}/{quote(filename, safe="")}')
        sequences.append(dict(name=path.parent.name, split=seeds[0]['split'], seed=frame(seeds[0]),
                              frames=[frame(row) for row in sorted(rows, key=lambda r: r['timestamp_utc'])
                                      if row['label_source'] != 'sam2_seed_mask']))
    return sequences


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, output, payload, **kwargs):
        self.output = output
        self.payload = payload
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path in ('/', '/index.html'):
            data = (WEEK / 'viewer/index.html').read_bytes()
            mime = 'text/html; charset=utf-8'
        elif path == '/api/sequences':
            data = self.payload
            mime = 'application/json; charset=utf-8'
        elif path.startswith('/images/'):
            parts = path.split('/')
            if len(parts) != 4 or any(part in ('', '.', '..') or '\\' in part for part in parts[2:]):
                self.send_error(404)
                return
            image = (self.output / parts[2] / 'annotated' / parts[3]).resolve()
            if not image.is_relative_to(self.output) or image.suffix.lower() not in ('.jpg', '.jpeg', '.png') or not image.is_file():
                self.send_error(404, 'Annotated image not found')
                return
            data = image.read_bytes()
            mime = 'image/png' if image.suffix.lower() == '.png' else 'image/jpeg'
        elif path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=WEEK / 'outputs/sam2_backward')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    output = args.output.resolve()
    sequences = load_sequences(output)
    payload = json.dumps(sequences, allow_nan=False).encode('utf-8')
    handler = partial(Handler, output=output, payload=payload)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler)
    print(f'{len(sequences)} sequences loaded. Open http://127.0.0.1:{args.port}', flush=True)
    print('Press Ctrl+C to stop. Restart to load newly completed sequences.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
