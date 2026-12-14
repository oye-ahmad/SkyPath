"""OPTIONAL: run the Molmo vision-language model (as in UAV-VLA) on the benchmark and
score it with exactly the same metrics as the classical detectors.

Needs an NVIDIA GPU. The 4-bit model used by the paper (~7 GB) runs on a free Google
Colab T4 (16 GB). Install first:
    pip install "transformers==4.46.3" accelerate bitsandbytes einops pillow torch torchvision

Run (writes outputs/molmo/<class>_points.csv in the same image,class,x,y format):
    python scripts/molmo_compare.py --cls building --prompt "Point to all the buildings."
    python scripts/molmo_compare.py --cls water --prompt "Point to all lakes and ponds."
Then score:
    python scripts/molmo_compare.py --cls water --score-only --labels data/labels/water_labels.csv
    python scripts/molmo_compare.py --cls building --score-only

Molmo answers with XML such as
    <points x1="40.2" y1="39.5" x2="47.7" y2="39.0" alt="buildings">buildings</points>
    <point x="61.5" y="40.6" alt="pond">pond</point>
where x and y are PERCENTAGES of the image width and height (0-100).
"""
import _path  # noqa: F401
import argparse
import csv
import re
import time
from pathlib import Path
from uavmission import config
from uavmission.benchmark import load_ground_truth
from uavmission.dataset import load_benchmark, load_point_labels
from uavmission.evaluation import match_points, knn_error_uavvla, summary_stats

DEFAULT_MODEL = "cyan2k/molmo-7B-D-bnb-4bit"     # the 4-bit Molmo-7B-D used in the paper
# full precision alternative (needs ~24 GB VRAM): "allenai/Molmo-7B-D-0924"


def parse_points(text: str, width: int, height: int):
    """Extract (x_px, y_px) from Molmo's <point .../> and <points .../> tags."""
    pts = []
    for m in re.finditer(r"<points?\b([^>]*)>", text):
        attrs = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', m.group(1)))
        if "x" in attrs and "y" in attrs:
            pts.append((float(attrs["x"]), float(attrs["y"])))
        k = 1
        while f"x{k}" in attrs and f"y{k}" in attrs:
            pts.append((float(attrs[f"x{k}"]), float(attrs[f"y{k}"])))
            k += 1
    return [(x / 100.0 * width, y / 100.0 * height) for x, y in pts
            if 0 <= x <= 100 and 0 <= y <= 100]


def run_molmo(cls, prompt, model_name, out_csv):
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
    if not torch.cuda.is_available():
        raise SystemExit("Molmo needs a CUDA GPU (use Google Colab with a T4 if you have none).")
    proc = AutoProcessor.from_pretrained(model_name, trust_remote_code=True,
                                         torch_dtype="auto", device_map="auto")
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True,
                                                 torch_dtype="auto", device_map="auto")
    rows, t0 = [], time.time()
    for s in load_benchmark():
        img = Image.open(s.path).convert("RGB")
        inputs = proc.process(images=[img], text=prompt)
        inputs = {k: v.to(model.device).unsqueeze(0) for k, v in inputs.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate_from_batch(
                inputs, GenerationConfig(max_new_tokens=1024, stop_strings="<|endoftext|>"),
                tokenizer=proc.tokenizer)
        text = proc.tokenizer.decode(out[0, inputs["input_ids"].size(1):],
                                     skip_special_tokens=True)
        pts = parse_points(text, img.width, img.height)
        print(f"image {s.image_id:2d}: {len(pts):3d} points   raw: {text[:100]!r}")
        rows += [(s.image_id, cls, x, y) for x, y in pts]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "class", "x", "y"])
        w.writerows(rows)
    print(f"Molmo time for 30 images: {time.time() - t0:.0f} s -> {out_csv}")


def score(cls, pred_csv, labels, tau):
    samples = load_benchmark()
    gt = load_ground_truth(cls, labels, samples)
    pred = load_point_labels(pred_csv)
    tot, knn = None, []
    for s in samples:
        p = [s.bounds.pixel_to_gps(*q) for q in pred.get(s.image_id, {}).get(cls, [])]
        g = gt.get(s.image_id, [])
        m = match_points(p, g, tau)
        tot = m if tot is None else tot + m
        if p and g:
            home = s.bounds.home()
            knn.append(knn_error_uavvla([home] + g, [home] + p))
    k = summary_stats(knn)
    print(f"Molmo {cls}: P {tot.precision:.3f} R {tot.recall:.3f} F1 {tot.f1:.3f} "
          f"(TP {tot.tp} FP {tot.fp} FN {tot.fn}); KNN mean {k['mean']:.1f} m, "
          f"median {k['median']:.1f} m, max {k['max']:.1f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, choices=["water", "roundabout", "building"])
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--tau", type=float, default=config.MATCH_THRESHOLD_M)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    out_csv = config.OUTPUT_DIR / "molmo" / f"{a.cls}_points.csv"
    if not a.score_only:
        prompt = a.prompt or {"building": "This is the satellite image of a city. "
                                          "Please, point all the buildings.",
                              "water": "This is a satellite image. Point to all lakes and ponds.",
                              "roundabout": "This is a satellite image. Point to all roundabouts."
                              }[a.cls]
        run_molmo(a.cls, prompt, a.model, out_csv)
    score(a.cls, out_csv, a.labels, a.tau)


if __name__ == "__main__":
    main()
