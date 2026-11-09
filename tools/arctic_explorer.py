#!/usr/bin/env python3
"""Small, dependency-free localhost browser for the ARCTIC image dataset.

Run:
    python arctic_explorer.py --root /path/to/arctic/data/arctic_data/data

The root may also be the repository's ``arctic`` directory or its
``data/arctic_data`` directory. Only file names are indexed at startup; the
browser requests the first, middle, and last image for each sequence.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import parse_qs, quote, unquote, urlparse

FRAME_RE = re.compile(r"(\d+)(?:\.[^.]+)$")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def natural_key(path: Path) -> tuple:
    return tuple(int(part) if part.isdigit() else part.lower()
                 for part in re.split(r"(\d+)", path.name))


def find_data_root(root: Path) -> Path:
    candidates = (
        root,
        root / "data" / "arctic_data" / "data",
        root / "arctic_data" / "data",
    )
    for candidate in candidates:
        if (candidate / "splits_json").is_dir() and (
            (candidate / "cropped_images").is_dir()
            or (candidate / "images").is_dir()
        ):
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find ARCTIC data under {root}. Expected splits_json/ and "
        "cropped_images/ or images/."
    )


def load_splits(data_root: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for protocol in sorted((data_root / "splits_json").glob("protocol_*.json")):
        with protocol.open(encoding="utf-8") as handle:
            data = json.load(handle)
        for split_name, sequences in data.items():
            result[f"{protocol.stem.removeprefix('protocol_')}/{split_name}"] = set(
                sequences
            )
    return result


def sequence_images(data_root: Path, sequence: str, view: int, prefer: str) -> list[dict]:
    variants = [prefer, "full" if prefer == "cropped" else "cropped"]
    for variant in variants:
        base = data_root / ("cropped_images" if variant == "cropped" else "images")
        directory = base / sequence / str(view)
        if not directory.is_dir():
            continue
        files = sorted(
            (path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS),
            key=natural_key,
        )
        if not files:
            continue
        chosen = [files[0], files[len(files) // 2], files[-1]]
        labels = ["start", "middle", "end"]
        return [
            {
                "label": label,
                "frame": int(FRAME_RE.search(path.name).group(1))
                if FRAME_RE.search(path.name)
                else path.stem,
                "url": "/image/" + quote(path.relative_to(data_root).as_posix()),
                "variant": variant,
            }
            for label, path in zip(labels, chosen)
        ]
    return []


def build_catalog(data_root: Path, view: int, prefer: str) -> dict:
    split_membership = load_splits(data_root)
    all_sequences = set().union(*split_membership.values()) if split_membership else set()
    if not all_sequences:
        image_root = data_root / ("cropped_images" if prefer == "cropped" else "images")
        all_sequences = {
            path.relative_to(image_root).parts[0] + "/" + path.relative_to(image_root).parts[1]
            for path in image_root.glob("*/*/*/*")
            if path.is_file()
        }

    records = []
    for sequence in sorted(all_sequences):
        images = sequence_images(data_root, sequence, view, prefer)
        if not images:
            continue
        memberships = sorted(name for name, members in split_membership.items() if sequence in members)
        subject, name = sequence.split("/", 1)
        records.append(
            {
                "id": sequence,
                "subject": subject,
                "name": name,
                "splits": memberships or ["unassigned"],
                "frames": images,
            }
        )
    return {
        "root": str(data_root),
        "view": view,
        "prefer": prefer,
        "sequences": records,
        "splits": sorted({split for record in records for split in record["splits"]}),
    }


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ARCTIC Dataset Explorer</title>
<style>
:root { color-scheme: dark; --bg:#10131a; --panel:#191e28; --line:#303949; --text:#edf2f7; --muted:#9ba8b8; --accent:#72d6c9; }
* { box-sizing:border-box } body { margin:0; background:var(--bg); color:var(--text); font:14px system-ui,sans-serif }
header { position:sticky; top:0; z-index:2; padding:22px 4vw 18px; background:#10131af2; border-bottom:1px solid var(--line); backdrop-filter:blur(8px) }
h1 { margin:0 0 5px; font-size:clamp(22px,3vw,34px) } .subtitle { color:var(--muted) }
.toolbar { display:flex; flex-wrap:wrap; gap:10px; margin-top:18px } input,select { color:var(--text); background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:9px 11px }
input { min-width:260px; flex:1 } main { padding:25px 4vw 50px; max-width:1600px; margin:auto }
#status { color:var(--muted); margin-bottom:18px } .group { margin:28px 0 38px } .group h2 { font-size:20px; border-bottom:1px solid var(--line); padding-bottom:10px }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(350px,1fr)); gap:16px }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:hidden; min-width:0 }
.card-head { padding:14px 15px 10px; display:flex; justify-content:space-between; gap:10px } .title { font-weight:700; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
.subject { color:var(--accent); font-size:12px; font-weight:700; letter-spacing:.08em } .count { color:var(--muted); font-size:12px }
.frames { display:grid; grid-template-columns:repeat(3,1fr); gap:3px; background:#0b0d12 } figure { margin:0; position:relative; min-width:0 } figure img { display:block; width:100%; aspect-ratio:4/3; object-fit:cover; background:#0b0d12 } figcaption { padding:6px 8px; color:var(--muted); font-size:11px; background:#11151d }
.empty { padding:40px 10px; color:var(--muted); text-align:center } .error { color:#ff9b9b }
@media (max-width:600px) { .grid { grid-template-columns:1fr } input { min-width:100% } }
</style></head>
<body><header><h1>ARCTIC Dataset Explorer</h1><div class="subtitle">Three representative frames per sequence, grouped by split</div>
<div class="toolbar"><input id="search" placeholder="Search sequence, subject, or split…"><select id="split"><option value="">All splits</option></select><select id="view"><option value="0">View 0 · Egocentric</option><option value="1" selected>View 1 · Allocentric</option><option value="2">View 2 · Allocentric</option><option value="3">View 3 · Allocentric</option><option value="4">View 4 · Allocentric</option><option value="5">View 5 · Allocentric</option><option value="6">View 6 · Allocentric</option><option value="7">View 7 · Allocentric</option><option value="8">View 8 · Allocentric</option></select><select id="variant"><option value="cropped">Cropped images</option><option value="full">Full images</option></select></div></header>
<main><div id="status">Loading catalog…</div><div id="results"></div></main>
<script>
const state={catalog:null};
async function load(){const params=new URLSearchParams({view:view.value,prefer:variant.value}); const r=await fetch('/api/catalog?'+params); if(!r.ok) throw Error(await r.text()); state.catalog=await r.json(); split.innerHTML='<option value="">All splits</option>'+state.catalog.splits.map(x=>`<option>${x}</option>`).join(''); render()}
function render(){const q=search.value.toLowerCase().trim(), wanted=split.value; const rows=state.catalog.sequences.filter(x=>(!wanted||x.splits.includes(wanted))&&(!q||`${x.id} ${x.splits.join(' ')}`.toLowerCase().includes(q))); const groups={}; rows.forEach(x=>x.splits.forEach(s=>{if(!wanted||s===wanted)(groups[s]??=[]).push(x)})); status.textContent=`${rows.length} sequences · view ${state.catalog.view} · ${state.catalog.prefer} preference`; results.innerHTML=Object.entries(groups).sort().map(([name,items])=>`<section class="group"><h2>${name} <span class="count">${items.length} sequences</span></h2><div class="grid">${items.map(card).join('')}</div></section>`).join('')||'<div class="empty">No sequences match the current filters.</div>'}
function card(x){return `<article class="card"><div class="card-head"><div><div class="subject">${x.subject.toUpperCase()}</div><div class="title" title="${x.id}">${x.name}</div></div><div class="count">${x.frames[2]?.frame ?? 0} frames</div></div><div class="frames">${x.frames.map(f=>`<figure><img loading="lazy" src="${f.url}" alt="${x.id} ${f.label} frame ${f.frame}"><figcaption>${f.label} · frame ${f.frame}</figcaption></figure>`).join('')}</div></article>`}
for(const id of ['search','split']) document.getElementById(id).addEventListener('input',render);
split.addEventListener('change',render); view.addEventListener('change',load); variant.addEventListener('change',load);
load().catch(e=>{status.innerHTML='<span class="error">'+e.message+'</span>'});
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    catalog: ClassVar[dict] = {}
    data_root: Path

    def send_bytes(self, content: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/catalog":
            query = parse_qs(parsed.query)
            try:
                view = int(query.get("view", ["1"])[0])
                if not 0 <= view <= 8:
                    raise ValueError("view must be between 0 and 8")
                prefer = query.get("prefer", ["cropped"])[0]
                if prefer not in {"cropped", "full"}:
                    raise ValueError("prefer must be cropped or full")
                payload = build_catalog(self.data_root, view, prefer)
                self.send_bytes(json.dumps(payload).encode(), "application/json")
            except (ValueError, OSError, json.JSONDecodeError) as error:
                self.send_bytes(str(error).encode(), "text/plain; charset=utf-8", 400)
            return
        if parsed.path.startswith("/image/"):
            relative = unquote(parsed.path.removeprefix("/image/"))
            target = (self.data_root / relative).resolve()
            if self.data_root not in target.parents or not target.is_file() or target.suffix.lower() not in IMAGE_EXTENSIONS:
                self.send_error(404)
                return
            self.send_bytes(target.read_bytes(), mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            return
        self.send_error(404)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[arctic-explorer] {fmt % args}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="ARCTIC data, arctic_data, or repository root")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        data_root = find_data_root(args.root)
    except FileNotFoundError as error:
        parser.error(str(error))
    Handler.data_root = data_root
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ARCTIC explorer: http://{args.host}:{args.port}/")
    print(f"Dataset root: {data_root}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
