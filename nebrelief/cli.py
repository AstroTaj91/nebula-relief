"""Command line: nebrelief bake <config.json> --out <folder>, then nebrelief serve <folder>."""
import argparse
import functools
import http.server
import json
import os
from .bake import bake


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nebrelief", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bake", help="build a scene folder from a config file")
    b.add_argument("config"); b.add_argument("--out", default="scene")
    s = sub.add_parser("serve", help="open a scene folder in a local web server")
    s.add_argument("folder"); s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    if a.cmd == "bake":
        cfg = json.load(open(a.config))
        scene = bake(cfg, a.out, base_dir=os.path.dirname(os.path.abspath(a.config)))
        print(f"wrote {a.out}/  ({scene['name']}; height range {scene['zmin']:.3f}..{scene['zmax']:.3f} box widths)")
        print(f"view it:  nebrelief serve {a.out}")
    else:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=a.folder)
        print(f"http://127.0.0.1:{a.port}/  (Ctrl+C to stop)")
        http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler).serve_forever()


if __name__ == "__main__":
    main()
