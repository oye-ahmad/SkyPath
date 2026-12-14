"""Free LLM / VLM layer (Google Gemini API free tier) with offline fallbacks.

Set an API key from https://aistudio.google.com/apikey :
    Linux / macOS : export GEMINI_API_KEY=...        Windows : setx GEMINI_API_KEY ...
or put the line GEMINI_API_KEY=... in a file called .env in the project folder (copy
.env.example). Optional: GEMINI_MODEL / GEMINI_VLM_MODEL to pin a model.

Three uses, all optional - without a key the pipeline still runs end to end:
  1. parse_command_llm  : natural-language command -> MissionRequest (JSON output)
                          fallback: the keyword parser in command_parser.py
  2. vlm_verify         : the VLM sees the image with numbered candidate dots and returns
                          which numbers really are the target class (removes false alarms)
  3. vlm_point          : the VLM points at every instance of the class (Gemini returns
                          [y, x] in 0..1000); used to FUSE with the IPA detections
Only the standard library is used for HTTP, so no extra package is needed.
"""
from __future__ import annotations
import base64
import json
import os
import re
import urllib.request
import cv2
import numpy as np
from .command_parser import MissionRequest, parse_command, KEYWORDS

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
CLASSES = ["building", "water", "road", "vegetation", "field", "roundabout"]


def api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


# Free-tier model names change over time; the first that answers is used and remembered.
# Override with GEMINI_MODEL (text) / GEMINI_VLM_MODEL (image tasks).
TEXT_MODELS = ["gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-flash-latest"]
VLM_MODELS = ["gemini-3.5-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]
_working: dict = {}
last_model_used: str | None = None


def load_dotenv(path=None) -> None:
    """Read KEY=VALUE lines from a .env file into os.environ (keys already set win).
    Looks in the project root and the current folder. The .env file is never shipped."""
    from pathlib import Path
    cands = [Path(path)] if path else [Path(__file__).resolve().parents[1] / ".env",
                                       Path.cwd() / ".env"]
    for f in cands:
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()


def model_name(vision: bool = False) -> str:
    env = os.environ.get("GEMINI_VLM_MODEL" if vision else "GEMINI_MODEL")
    return env or _working.get(vision) or (VLM_MODELS if vision else TEXT_MODELS)[0]


def _post(model: str, body: dict, key: str, timeout: int) -> dict:
    req = urllib.request.Request(API.format(model=model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _call(parts: list, json_out: bool = True, timeout: int = 90) -> str:
    global last_model_used
    key = api_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    vision = any("inline_data" in p for p in parts)
    body = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.1}}
    if json_out:
        body["generationConfig"]["responseMimeType"] = "application/json"
    env = os.environ.get("GEMINI_VLM_MODEL" if vision else "GEMINI_MODEL")
    models = [env] if env else ([_working[vision]] if vision in _working else
                                (VLM_MODELS if vision else TEXT_MODELS))
    err = None
    import time
    import urllib.error
    for mdl in models:
        for attempt in range(3):
            try:
                out = _post(mdl, body, key, timeout)
                _working[vision] = last_model_used = mdl
                return "".join(p.get("text", "") for p in out["candidates"][0]["content"]["parts"])
            except urllib.error.HTTPError as e:     # 503 busy / 429 rate limit -> retry
                err = e
                if e.code in (429, 500, 503) and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                break                               # 404 retired model, 400 ... -> next model
            except Exception as e:                  # timeout, network
                err = e
                break
    raise RuntimeError(f"Gemini call failed ({err})")


def _image_part(img_bgr: np.ndarray) -> dict:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"inline_data": {"mime_type": "image/jpeg",
                            "data": base64.b64encode(buf.tobytes()).decode()}}


def _json(text: str):
    m = re.search(r"[\[{].*[\]}]", text, re.S)
    return json.loads(m.group(0) if m else text)


# ------------------------------------------------------------------ 1. command parsing
PARSE_PROMPT = """You convert a drone operator's command into JSON for a mission planner.
Target classes you may use (choose the closest, one or more): {classes}.
Synonyms: lake/pond/pool/reservoir -> water; house/roof/warehouse/barn -> building;
street/highway/road -> road; trees/forest/woods/greenery/park/vegetation -> vegetation;
farmland/crops/field -> field; traffic circle/rotary -> roundabout.
Mode: use "auto" unless the command EXPLICITLY asks for a pattern. "area" only when it says
survey / map / scan / cover / sweep the whole area; "lines" only when it says follow / along /
patrol; "points" only when it says visit each / every one. "fly over X" is "auto".
return_home is true unless the command says not to come back; loiter_s is 0 unless it asks
to hover / wait / circle.
Return ONLY this JSON:
{{"classes": [..], "mode": "points|lines|area|auto", "altitude_m": number or null,
  "return_home": true/false, "loiter_s": number, "max_targets": int or null,
  "order": "shortest|north_to_south|south_to_north|west_to_east|east_to_west"}}
Command: "{cmd}"
"""


def parse_command_llm(text: str, verbose: bool = True) -> tuple[MissionRequest, str]:
    """Returns (request, source) where source is 'gemini' or 'keywords'."""
    base = parse_command(text)                     # also gives defaults (altitude etc.)
    if not api_key():
        return base, "keywords"
    try:
        js = _json(_call([{"text": PARSE_PROMPT.format(classes=", ".join(CLASSES), cmd=text)}]))
        cls = [c for c in js.get("classes", []) if c in CLASSES]
        if not cls:
            return base, "keywords"
        base.classes = cls
        if js.get("altitude_m"):
            base.altitude_m = float(js["altitude_m"])
        if js.get("return_home") is not None:
            base.return_home = bool(js["return_home"])
        if js.get("loiter_s") is not None:
            base.loiter_s = float(js["loiter_s"])
        if js.get("max_targets"):
            base.max_targets = int(js["max_targets"])
        if js.get("order"):
            base.order = js["order"]
        if js.get("mode") in ("points", "lines", "area"):
            base.mode = js["mode"]
        return base, "gemini"
    except Exception as e:  # network error, quota, bad JSON -> offline parser
        if verbose:
            print(f"  [gemini] command parsing failed ({e}); using keyword parser")
        return base, "keywords"


# ------------------------------------------------------------------ 2. verification
VERIFY_PROMPT = """This is a north-up satellite image (about 1.5 m per pixel). Numbered red
dots mark candidate {cls} detections from a classical image-processing detector.
For each number decide whether the dot lies on a real {what}.
Return ONLY JSON: {{"keep": [numbers that are correct], "reject": [numbers that are wrong]}}"""
WHAT = {"building": "building roof", "water": "water body (lake, pond, reservoir)",
        "road": "road", "vegetation": "area of trees or vegetation",
        "field": "agricultural field", "roundabout": "roundabout"}


def draw_numbered(img: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    out = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for k, (x, y) in enumerate(pts, 1):
        p = (int(x * 2), int(y * 2))
        cv2.circle(out, p, 6, (0, 0, 255), -1)
        cv2.putText(out, str(k), (p[0] + 7, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 3)
        cv2.putText(out, str(k), (p[0] + 7, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 1)
    return out


def vlm_verify(img: np.ndarray, cls: str, pts: list[tuple[float, float]]) -> list[bool] | None:
    """True/False per candidate, or None if the VLM is unavailable."""
    if not api_key() or not pts:
        return None
    try:
        js = _json(_call([{"text": VERIFY_PROMPT.format(cls=cls, what=WHAT.get(cls, cls))},
                          _image_part(draw_numbered(img, pts))]))
        keep = {int(k) for k in js.get("keep", [])}
        return [(k + 1) in keep for k in range(len(pts))]
    except Exception as e:
        print(f"  [gemini] verification failed ({e}); keeping all detections")
        return None


# ------------------------------------------------------------------ 3. pointing
POINT_PROMPT = """Point to every {what} in this north-up satellite image.
Return ONLY JSON: [{{"point": [y, x], "label": "{cls}"}}, ...] with y and x normalised to
0-1000. At most 40 points."""


def vlm_point(img: np.ndarray, cls: str) -> list[tuple[float, float]] | None:
    if not api_key():
        return None
    try:
        js = _json(_call([{"text": POINT_PROMPT.format(cls=cls, what=WHAT.get(cls, cls))},
                          _image_part(img)]))
        if isinstance(js, dict):          # {"points": [...]} instead of a bare list
            js = next((v for v in js.values() if isinstance(v, list)), [])
        h, w = img.shape[:2]
        return [(float(p["point"][1]) / 1000 * w, float(p["point"][0]) / 1000 * h)
                for p in js if isinstance(p, dict) and len(p.get("point", [])) == 2]
    except Exception as e:
        print(f"  [gemini] pointing failed ({e})")
        return None


__all__ = ["parse_command_llm", "vlm_verify", "vlm_point", "api_key", "KEYWORDS"]
