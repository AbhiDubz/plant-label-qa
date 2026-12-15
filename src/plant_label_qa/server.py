"""Web demo server: serves the page in web/ and a small JSON API over the checks.

Run: uv run python -m plant_label_qa.server   (then open http://127.0.0.1:8765)
The page keeps the tags; the server is stateless.
"""

from __future__ import annotations

import argparse
import io
from functools import lru_cache
from pathlib import Path

import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.requests import Request as HttpRequest
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .config import CROPS, DATA_DIR, RAW_DIR, REPO_ROOT
from .data import find_species_root
from .demo import load_lookalike_thresholds, load_readiness_model
from .embed import load_embeddings
from .experiments import DEFAULT_EMBEDDINGS
from .fewshot import RULES
from .webapi import FIELD_SIZES, assess_payload, field_plants, parse_request, truth_payload

WEB_DIR = REPO_ROOT / "web"
THUMB_DIR = DATA_DIR / "thumbs"
THUMB_SIZE = 288


@lru_cache(maxsize=1)
def state():
    emb = load_embeddings(DEFAULT_EMBEDDINGS)
    return emb, find_species_root(RAW_DIR), load_lookalike_thresholds()


def index(_: HttpRequest) -> Response:
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


def options(_: HttpRequest) -> Response:
    emb, _, _ = state()
    return JSONResponse({"crops": list(CROPS), "rules": list(RULES),
                         "sizes": [*FIELD_SIZES, len(emb.species)]})


def field(request: HttpRequest) -> Response:
    emb, _, _ = state()
    try:
        req = parse_request(dict(request.query_params), len(emb.species))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    _, order = field_plants(len(emb.species), req.size, req.seed)
    return JSONResponse({"plants": [int(i) for i in order]})


async def _body(request: HttpRequest) -> dict:
    body = await request.json()
    if not isinstance(body, dict):
        raise ValueError("send a JSON object")
    return body


async def assess_endpoint(request: HttpRequest) -> Response:
    emb, _, thresholds = state()
    try:
        req = parse_request(await _body(request), len(emb.species))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse(assess_payload(emb.emb, req, load_readiness_model(req.rule), thresholds))


async def truth_endpoint(request: HttpRequest) -> Response:
    emb, _, _ = state()
    try:
        req = parse_request(await _body(request), len(emb.species))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse(truth_payload(emb.emb, emb.species, req))


def thumb(request: HttpRequest) -> Response:
    """A square JPEG thumbnail of one plant, cached on disk after the first request."""
    emb, image_root, _ = state()
    i = request.path_params["plant"]
    if not 0 <= i < len(emb.paths):
        return Response(status_code=404)
    cached = THUMB_DIR / f"{i}.jpg"
    if not cached.exists():
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        with Image.open(image_root / str(emb.paths[i])) as im:
            small = im.convert("RGB").resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=82)
        cached.write_bytes(buf.getvalue())
    return FileResponse(cached, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


app = Starlette(routes=[
    Route("/", index),
    Route("/api/options", options),
    Route("/api/field", field),
    Route("/api/assess", assess_endpoint, methods=["POST"]),
    Route("/api/truth", truth_endpoint, methods=["POST"]),
    Route("/thumb/{plant:int}.jpg", thumb),
    Mount("/static", StaticFiles(directory=WEB_DIR), name="static"),
])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1",
                    help="use 0.0.0.0 to open the demo from a tablet on the same network")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if not DEFAULT_EMBEDDINGS.exists() or not RAW_DIR.exists():
        raise SystemExit("Dataset or embeddings not found. Follow the Data and Run steps in README.md.")
    state()
    print(f"Tag check is running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
