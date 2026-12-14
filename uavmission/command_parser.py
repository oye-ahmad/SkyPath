"""Keyword-based command parser (replaces the GPT 'goal extraction' module of UAV-VLA).

parse_command("Fly over all lakes and ponds at 80 m and come back")
  -> MissionRequest(classes=['water'], altitude_m=80.0, return_home=True, ...)
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from .config import DEFAULT_ALTITUDE_M

# keyword -> target class. Longer phrases are checked first so "water tower" could be
# mapped differently from "water" if you add it.
KEYWORDS: dict[str, str] = {
    # water bodies
    "lake": "water", "lakes": "water", "pond": "water", "ponds": "water",
    "water": "water", "water body": "water", "water bodies": "water",
    "reservoir": "water", "lagoon": "water", "pool": "water", "basin": "water",
    # roundabouts
    "roundabout": "roundabout", "roundabouts": "roundabout",
    "traffic circle": "roundabout", "rotary": "roundabout", "circle junction": "roundabout",
    # buildings (stretch goal)
    "building": "building", "buildings": "building", "house": "building",
    "houses": "building", "warehouse": "building", "warehouses": "building",
    "roof": "building", "roofs": "building", "structure": "building", "hangar": "building",
    "barn": "building", "barns": "building", "factory": "building", "factories": "building",
    # roads
    "road": "road", "roads": "road", "street": "road", "streets": "road",
    "highway": "road", "highways": "road", "lane": "road", "lanes": "road",
    # vegetation
    "tree": "vegetation", "trees": "vegetation", "forest": "vegetation",
    "forests": "vegetation", "woods": "vegetation", "woodland": "vegetation",
    "vegetation": "vegetation", "greenery": "vegetation", "green area": "vegetation",
    "green areas": "vegetation", "bushes": "vegetation",
    # agricultural fields
    "field": "field", "fields": "field", "farmland": "field", "farm land": "field",
    "crop": "field", "crops": "field", "cropland": "field", "agricultural": "field",
}
# words that ask for an area survey (lawn-mower) or for following a line
MODE_WORDS = {
    "survey": "area", "cover": "area", "coverage": "area", "map": "area", "mapping": "area",
    "scan": "area", "sweep": "area", "inspect the area": "area", "entire": "area",
    "follow": "lines", "along": "lines", "patrol": "lines",
    "visit": "points", "each": "points", "every": "points",
}
DEFAULT_MODE = {"building": "points", "water": "points", "roundabout": "points",
                "road": "lines", "vegetation": "area", "field": "area"}
ORDER_WORDS = {
    "north to south": "north_to_south", "south to north": "south_to_north",
    "west to east": "west_to_east", "east to west": "east_to_west",
    "shortest": "shortest", "optimal": "shortest", "as listed": "as_listed",
}


@dataclass
class MissionRequest:
    raw: str
    classes: list[str] = field(default_factory=list)
    altitude_m: float = DEFAULT_ALTITUDE_M
    return_home: bool = True
    land_at_home: bool = True
    loiter_s: float = 0.0            # seconds to hover/circle over each target
    order: str = "shortest"
    max_targets: int | None = None
    mode: str = "auto"               # auto | points | lines | area

    def mode_for(self, cls: str) -> str:
        """Planning mode for one class: explicit words win, else the class default.
        Lines only make sense for roads; area works for every class (survey its mask)."""
        if self.mode == "area":
            return "area"
        if self.mode == "lines" and cls == "road":
            return "lines"
        if self.mode == "points" and cls != "road":
            return "points"
        return DEFAULT_MODE.get(cls, "points")


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def parse_command(text: str) -> MissionRequest:
    t = " " + text.lower().strip() + " "
    req = MissionRequest(raw=text)

    # 1) target classes, in the order they first appear in the sentence
    hits = []
    for kw in sorted(KEYWORDS, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(kw) + r"\b", t):
            hits.append((m.start(), KEYWORDS[kw]))
    for _, cls in sorted(hits):
        if cls not in req.classes:
            req.classes.append(cls)

    # 2) altitude: "at 80 m", "height of 120 meters", "altitude 50m", "at 300 ft"
    m = re.search(r"(?:at|height(?: of)?|altitude(?: of)?|alt)\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*"
                  r"(m|meter|meters|metre|metres|ft|feet)?\b", t)
    if m:
        val = _number(m.group(1))
        if val is not None:
            req.altitude_m = val * 0.3048 if (m.group(2) or "").startswith(("ft", "feet")) else val

    # 3) return home / land
    if re.search(r"\b(do not|don't|dont|no)\s+(return|come back)", t):
        req.return_home = False
    if re.search(r"\b(do not|don't|dont)\s+land\b", t):
        req.land_at_home = False

    # 4) hover / circle at each target: "circle each", "hover 10 s", "loiter for 5 seconds"
    if re.search(r"\b(hover|loiter|circle|orbit|wait)\w*\b", t):
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", t)
        req.loiter_s = float(m.group(1)) if m else 5.0

    # 5) visiting order
    for phrase, order in ORDER_WORDS.items():
        if phrase in t:
            req.order = order
            break

    # 6) planning mode: survey / cover -> area; follow / along -> lines
    for phrase, mode in sorted(MODE_WORDS.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"\b" + re.escape(phrase) + r"\b", t):
            req.mode = mode
            break

    # 7) "first 3", "up to 5 targets"
    m = re.search(r"\b(?:first|up to|at most|max(?:imum)?)\s+(\d+)\b", t)
    if m:
        req.max_targets = int(m.group(1))
    return req
