"""The image processing and analysis (IPA) chain.

One call, ``run_ipa_chain(img)``, does three things and keeps every intermediate image so the
report can show it:

A. ANALYSIS of the raw image (what is wrong with it?)
   - noise level estimate (wavelet-based sigma, Donoho), histogram, Fourier spectrum,
     quality metrics: entropy, RMS contrast, sharpness (variance of Laplacian), colourfulness

B. ENHANCEMENT, applied in sequence (each step fixes one problem):
   1  Non-local means denoising ............... sensor / JPEG noise (patch similarity)
   2  Grey-world white balance ................ colour cast
   3  Homomorphic filtering (FFT) ............. uneven illumination (log + high-emphasis)
   4  Adaptive gamma correction ............... global brightness (gamma from mean)
   5  CLAHE on CIELAB L ....................... local contrast, without shifting colours
   6  Guided filter (He et al.) ............... edge-preserving smoothing
   7  Unsharp masking ......................... restores edge sharpness
   (+ Multi-scale Retinex, computed for comparison only)

C. FEATURE MAPS on the enhanced image (used by the class detectors):
   colour spaces (HSV, CIELAB), colour indices (excess green ExG, VARI, blue-water index),
   texture (local std, local entropy, Gabor energy, LBP), edges (Sobel, Scharr, LoG, auto
   Canny), morphology (white / black top-hat), Hessian ridge filter (Sato) for roads,
   segmentation (Otsu, adaptive threshold, k-means colour clustering, mean-shift filtering,
   SLIC superpixels).

Every array is kept in ``IPAResult.stages`` (name -> BGR or grey uint8 image) and can be
written to disk with ``save_stages`` as numbered PNGs plus one contact sheet.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np

# ------------------------------------------------------------------ parameters
IPA = dict(
    nlm_h_factor=0.35,       # NLM strength h = factor * estimated sigma (clamped 3..7);
                             # the wavelet sigma over-estimates on textured scenes
    grey_world_alpha=0.5,    # 0 = off, 1 = full grey-world correction
    homo_gamma_low=0.75,     # homomorphic: gain for low frequencies (illumination)
    homo_gamma_high=1.25,    # ... and for high frequencies (reflectance / detail)
    homo_cutoff=30.0,        # Gaussian cutoff D0 in frequency samples
    gamma_clip=(0.7, 1.4),
    clahe_clip=2.0, clahe_tile=8,
    guided_radius=4, guided_eps=0.01,
    unsharp_sigma=1.5, unsharp_amount=0.6,
    kmeans_k=6,
    slic_segments=400, slic_compactness=10.0,
    gabor_lambda=10.0, gabor_sigma=4.0,
)


@dataclass
class IPAResult:
    original: np.ndarray
    enhanced: np.ndarray
    stages: dict = field(default_factory=dict)      # ordered: name -> image (for the report)
    feats: dict = field(default_factory=dict)       # name -> float/int array (for detectors)
    metrics: dict = field(default_factory=dict)     # numbers for the report
    captions: dict = field(default_factory=dict)    # name -> one-line explanation


# ================================================================== basic tools
def to_u8(a: np.ndarray, lo_pct: float = 1, hi_pct: float = 99) -> np.ndarray:
    """Percentile contrast stretch of any array to 0..255 (for display and thresholds)."""
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, lo_pct), np.percentile(a, hi_pct)
    if hi - lo < 1e-9:
        return np.zeros(a.shape, np.uint8)
    return np.clip((a - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Wavelet-based noise estimate (Donoho): sigma = median(|HH1|) / 0.6745."""
    try:
        from skimage.restoration import estimate_sigma
        return float(estimate_sigma(gray.astype(np.float32), channel_axis=None))
    except Exception:  # pragma: no cover - fallback without skimage
        lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
        return float(np.median(np.abs(lap)) / 0.6745 / 2)


def quality_metrics(img_bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    b, g, r = [c.astype(float) for c in cv2.split(img_bgr)]
    rg, yb = r - g, 0.5 * (r + g) - b
    colourfulness = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    return dict(entropy_bits=round(entropy, 3),
                rms_contrast=round(float(gray.std()), 2),
                sharpness_lap_var=round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
                colourfulness=round(colourfulness, 2),
                mean_brightness=round(float(gray.mean()), 1),
                noise_sigma=round(estimate_noise_sigma(gray), 3))


def fft_log_spectrum(gray: np.ndarray) -> np.ndarray:
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    return to_u8(np.log1p(np.abs(F)), 0, 100)


# ================================================================== enhancement steps
def nlm_denoise(img: np.ndarray, sigma: float, factor: float) -> np.ndarray:
    h = float(np.clip(factor * sigma, 3, 7))
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def grey_world(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Grey-world assumption: the average colour of the scene is grey -> scale each channel.
    alpha blends the gain towards 1 (partial correction keeps natural vegetation colour)."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    gain = means.mean() / np.maximum(means, 1e-6)
    f *= 1 + alpha * (gain - 1)
    return np.clip(f, 0, 255).astype(np.uint8)


def homomorphic_L(img: np.ndarray, gl: float, gh: float, d0: float) -> np.ndarray:
    """Illumination-reflectance model I = L * R. log turns it into a sum, a Gaussian
    high-emphasis filter in the Fourier domain attenuates illumination (low freq.) and
    boosts reflectance (high freq.), exp returns to intensities. Applied to CIELAB L only."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32) / 255.0
    h, w = L.shape
    logL = np.log1p(L)
    F = np.fft.fftshift(np.fft.fft2(logL))
    u, v = np.meshgrid(np.arange(w) - w / 2, np.arange(h) - h / 2)
    D2 = u ** 2 + v ** 2
    H = (gh - gl) * (1 - np.exp(-D2 / (2 * d0 ** 2))) + gl
    out = np.expm1(np.real(np.fft.ifft2(np.fft.ifftshift(F * H))))
    # keep the original mean/std of L so the step corrects shading, not overall exposure
    out = (out - out.mean()) / (out.std() + 1e-6) * L.std() + L.mean()
    lab[:, :, 0] = np.clip(out * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def adaptive_gamma(img: np.ndarray, clip=(0.7, 1.4)) -> tuple[np.ndarray, float]:
    """Choose gamma so that the mean luminance maps to mid-grey: mean^gamma = 0.5."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    m = float(lab[:, :, 0].mean()) / 255.0
    gamma = float(np.clip(np.log(0.5) / np.log(max(min(m, 0.99), 0.01)), *clip))
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    lab[:, :, 0] = cv2.LUT(lab[:, :, 0], lut)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), gamma


def clahe_lab(img: np.ndarray, clip: float, tile: int) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clip, (tile, tile)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He, Sun & Tang (2010): q = a*I + b with a, b fitted in every (2r+1)^2 window.
    Smooths flat areas but keeps edges (where var(I) >> eps). Inputs float in [0,1]."""
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.blur(I, k), cv2.blur(p, k)
    varI = cv2.blur(I * I, k) - mI * mI
    covIp = cv2.blur(I * p, k) - mI * mp
    a = covIp / (varI + eps)
    b = mp - a * mI
    return cv2.blur(a, k) * I + cv2.blur(b, k)


def guided_smooth(img: np.ndarray, r: int, eps: float) -> np.ndarray:
    f = img.astype(np.float32) / 255.0
    out = np.dstack([guided_filter(f[:, :, c], f[:, :, c], r, eps) for c in range(3)])
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def unsharp(img: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def multiscale_retinex(img: np.ndarray, sigmas=(15, 80, 200)) -> np.ndarray:
    """MSR: R = mean_s [log I - log(G_s * I)]; removes illumination, kept for comparison."""
    f = img.astype(np.float32) + 1.0
    r = np.zeros_like(f)
    for s in sigmas:
        r += np.log(f) - np.log(cv2.GaussianBlur(f, (0, 0), s))
    r /= len(sigmas)
    return np.dstack([to_u8(r[:, :, c]) for c in range(3)])


# ================================================================== feature maps
def local_std(gray: np.ndarray, win: int) -> np.ndarray:
    g = gray.astype(np.float32)
    m = cv2.blur(g, (win, win))
    return np.sqrt(np.maximum(cv2.blur(g * g, (win, win)) - m * m, 0))


def auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    v = float(np.median(gray))
    return cv2.Canny(gray, int(max(0, (1 - sigma) * v)), int(min(255, (1 + sigma) * v)))


def gabor_energy(gray: np.ndarray, lambd: float, sigma: float, n_orient: int = 4) -> np.ndarray:
    g = gray.astype(np.float32) / 255.0
    resp = []
    for k in range(n_orient):
        kern = cv2.getGaborKernel((21, 21), sigma, np.pi * k / n_orient, lambd, 0.5, 0)
        kern -= kern.mean()
        resp.append(np.abs(cv2.filter2D(g, cv2.CV_32F, kern)))
    return np.max(resp, axis=0)


def compute_features(enh: np.ndarray, raw: np.ndarray, p: dict) -> tuple[dict, dict]:
    """Returns (feats, display_stages)."""
    from skimage.feature import local_binary_pattern
    from skimage.filters import sato
    from skimage.filters.rank import entropy as rank_entropy
    from skimage.morphology import disk
    from skimage.segmentation import slic, mark_boundaries

    F, S = {}, {}
    gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)
    raw_gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(enh, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(enh, cv2.COLOR_BGR2LAB)
    F.update(gray=gray, raw_gray=raw_gray, hsv=hsv, lab=lab,
             H=hsv[:, :, 0], S=hsv[:, :, 1], V=hsv[:, :, 2], L=lab[:, :, 0])
    S["C1_hsv_channels"] = np.hstack([cv2.cvtColor(hsv[:, :, i], cv2.COLOR_GRAY2BGR)
                                      for i in range(3)])
    S["C2_lab_channels"] = np.hstack([cv2.cvtColor(lab[:, :, i], cv2.COLOR_GRAY2BGR)
                                      for i in range(3)])

    # ---- colour indices (normalised chromaticity, robust to brightness)
    b, g, r = [c.astype(np.float32) for c in cv2.split(enh)]
    tot = b + g + r + 1e-6
    rn, gn, bn = r / tot, g / tot, b / tot
    F["exg"] = 2 * gn - rn - bn                               # excess green
    F["vari"] = (g - r) / (g + r - b + 1e-6)                  # visible atmospherically resist.
    F["vari"] = np.clip(F["vari"], -1, 1)
    F["water_idx"] = (b - r) / (b + r + 1e-6)                 # blue-water index (RGB "NDWI")
    S["C3_excess_green"] = cv2.applyColorMap(to_u8(F["exg"]), cv2.COLORMAP_SUMMER)
    S["C4_water_index"] = cv2.applyColorMap(to_u8(F["water_idx"]), cv2.COLORMAP_OCEAN)

    # ---- texture
    F["std11"] = local_std(raw_gray, 11)                      # on raw grey: enhancement adds texture
    F["entropy"] = rank_entropy(gray, disk(5)).astype(np.float32)
    F["gabor"] = gabor_energy(gray, p["gabor_lambda"], p["gabor_sigma"])
    lbp = local_binary_pattern(gray, 8, 1, "uniform")
    F["lbp"] = lbp
    F["lbp_var"] = local_std(lbp.astype(np.float32) * 25, 9)
    S["T1_local_std"] = cv2.applyColorMap(to_u8(F["std11"]), cv2.COLORMAP_INFERNO)
    S["T2_local_entropy"] = cv2.applyColorMap(to_u8(F["entropy"]), cv2.COLORMAP_INFERNO)
    S["T3_gabor_energy"] = cv2.applyColorMap(to_u8(F["gabor"]), cv2.COLORMAP_INFERNO)
    S["T4_lbp_codes"] = to_u8(lbp, 0, 100)

    # ---- edges and derivatives
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    F["sobel_mag"] = cv2.magnitude(gx, gy)
    F["sobel_dir"] = cv2.phase(gx, gy, angleInDegrees=True)
    sx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    sy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    F["scharr_mag"] = cv2.magnitude(sx, sy)
    F["log"] = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32), cv2.CV_32F)
    F["canny"] = auto_canny(cv2.GaussianBlur(gray, (5, 5), 0))
    S["E1_sobel_magnitude"] = to_u8(F["sobel_mag"])
    S["E2_scharr_magnitude"] = to_u8(F["scharr_mag"])
    S["E3_laplacian_of_gaussian"] = to_u8(np.abs(F["log"]))
    S["E4_auto_canny"] = F["canny"]

    # ---- morphology on luminance
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    F["tophat"] = cv2.morphologyEx(F["L"], cv2.MORPH_TOPHAT, se)      # small bright objects
    F["blackhat"] = cv2.morphologyEx(F["L"], cv2.MORPH_BLACKHAT, se)  # small dark objects
    S["M1_white_tophat"] = to_u8(F["tophat"])
    S["M2_black_tophat"] = to_u8(F["blackhat"])

    # ---- Hessian ridge filter (bright curvilinear structures = roads)
    F["ridge"] = sato(F["L"].astype(np.float32) / 255.0, sigmas=[1.5, 2.5, 3.5],
                      black_ridges=False)
    S["R1_hessian_ridge_sato"] = cv2.applyColorMap(to_u8(F["ridge"]), cv2.COLORMAP_JET)

    # ---- segmentation
    t_otsu, otsu = cv2.threshold(F["L"], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    F["otsu_L_thr"], F["otsu_L"] = float(t_otsu), otsu
    F["adaptive"] = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 31, -5)
    S["G1_otsu_on_L"] = otsu
    S["G2_adaptive_threshold"] = F["adaptive"]

    Z = lab.reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(Z, p["kmeans_k"], None, crit, 3, cv2.KMEANS_PP_CENTERS)
    F["kmeans"] = labels.reshape(gray.shape)
    q = centers.astype(np.uint8)[labels.ravel()].reshape(lab.shape)
    S["G3_kmeans_colour_clusters"] = cv2.cvtColor(q, cv2.COLOR_LAB2BGR)

    S["G4_mean_shift"] = cv2.pyrMeanShiftFiltering(enh, 10, 20)
    rgb = cv2.cvtColor(enh, cv2.COLOR_BGR2RGB)
    seg = slic(rgb, n_segments=p["slic_segments"], compactness=p["slic_compactness"],
               start_label=0)
    F["slic"] = seg
    S["G5_slic_superpixels"] = cv2.cvtColor(
        (mark_boundaries(rgb, seg, color=(1, 1, 0)) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return F, S


CAPTIONS = {
    "00_original": "Input satellite image",
    "A1_fft_spectrum": "Fourier log-magnitude spectrum (analysis)",
    "B1_nlm_denoised": "Non-local means denoising",
    "B2_grey_world": "Grey-world white balance",
    "B3_homomorphic": "Homomorphic filter (FFT) - illumination correction",
    "B4_adaptive_gamma": "Adaptive gamma correction",
    "B5_clahe": "CLAHE on CIELAB L",
    "B6_guided_filter": "Guided filter (edge-preserving smoothing)",
    "B7_unsharp_enhanced": "Unsharp masking = ENHANCED image",
    "B8_retinex_comparison": "Multi-scale Retinex (comparison only)",
    "C1_hsv_channels": "HSV: hue | saturation | value",
    "C2_lab_channels": "CIELAB: L | a | b",
    "C3_excess_green": "Excess-green index ExG = 2g-r-b",
    "C4_water_index": "Blue-water index (B-R)/(B+R)",
    "T1_local_std": "Texture: local standard deviation",
    "T2_local_entropy": "Texture: local entropy",
    "T3_gabor_energy": "Texture: Gabor filter-bank energy",
    "T4_lbp_codes": "Texture: local binary patterns",
    "E1_sobel_magnitude": "Sobel gradient magnitude",
    "E2_scharr_magnitude": "Scharr gradient magnitude",
    "E3_laplacian_of_gaussian": "Laplacian of Gaussian",
    "E4_auto_canny": "Canny edges (median-based thresholds)",
    "M1_white_tophat": "Morphological white top-hat (small bright objects)",
    "M2_black_tophat": "Morphological black top-hat (small dark objects)",
    "R1_hessian_ridge_sato": "Hessian ridge filter (Sato) - linear structures",
    "G1_otsu_on_L": "Otsu threshold on L",
    "G2_adaptive_threshold": "Adaptive Gaussian threshold",
    "G3_kmeans_colour_clusters": "k-means colour clustering (CIELAB)",
    "G4_mean_shift": "Mean-shift filtering",
    "G5_slic_superpixels": "SLIC superpixels",
}


# ================================================================== main entry point
class _NotifyDict(dict):
    """dict that calls on_set(name, image) whenever a stage is stored (live GUI updates)."""
    def __init__(self, on_set=None):
        super().__init__()
        self.on_set = on_set

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        if self.on_set is not None:
            self.on_set(k, v)

    def update(self, other=(), **kw):
        for k, v in dict(other, **kw).items():
            self[k] = v


def run_ipa_chain(img_bgr: np.ndarray, params: dict | None = None, on_stage=None) -> IPAResult:
    """on_stage(name, image) is called as soon as each stage image exists."""
    p = {**IPA, **(params or {})}
    res = IPAResult(original=img_bgr, enhanced=img_bgr, stages=_NotifyDict(on_stage))
    st = res.stages
    st["00_original"] = img_bgr
    gray0 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    st["A1_fft_spectrum"] = fft_log_spectrum(gray0)
    res.metrics["before"] = quality_metrics(img_bgr)
    sigma = res.metrics["before"]["noise_sigma"]

    x = nlm_denoise(img_bgr, sigma, p["nlm_h_factor"]); st["B1_nlm_denoised"] = x
    try:
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
        res.metrics["denoise_psnr_db"] = round(float(peak_signal_noise_ratio(img_bgr, x)), 2)
        res.metrics["denoise_ssim"] = round(float(structural_similarity(
            img_bgr, x, channel_axis=2)), 4)
    except Exception:
        pass
    x = grey_world(x, p["grey_world_alpha"]); st["B2_grey_world"] = x
    x = homomorphic_L(x, p["homo_gamma_low"], p["homo_gamma_high"], p["homo_cutoff"])
    st["B3_homomorphic"] = x
    x, gamma = adaptive_gamma(x, p["gamma_clip"]); st["B4_adaptive_gamma"] = x
    res.metrics["gamma"] = round(gamma, 3)
    x = clahe_lab(x, p["clahe_clip"], p["clahe_tile"]); st["B5_clahe"] = x
    x = guided_smooth(x, p["guided_radius"], p["guided_eps"]); st["B6_guided_filter"] = x
    x = unsharp(x, p["unsharp_sigma"], p["unsharp_amount"]); st["B7_unsharp_enhanced"] = x
    st["B8_retinex_comparison"] = multiscale_retinex(img_bgr)
    res.enhanced = x
    res.metrics["after"] = quality_metrics(x)

    feats, disp = compute_features(x, img_bgr, p)
    res.feats = feats
    st.update(disp)
    res.captions = dict(CAPTIONS)
    return res


# ================================================================== saving
def _caption(img: np.ndarray, text: str, width: int | None = None) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if width and img.shape[1] != width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])),
                         interpolation=cv2.INTER_AREA)
    bar = np.full((24, img.shape[1], 3), 30, np.uint8)
    scale = 0.45 if img.shape[1] >= 400 else 0.38
    cv2.putText(bar, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1,
                cv2.LINE_AA)
    return np.vstack([bar, img])


def contact_sheet(stages: dict, captions: dict, cols: int = 5, tile: int = 256) -> np.ndarray:
    tiles = []
    for name, im in stages.items():
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        im = cv2.resize(im, (tile, int(tile * im.shape[0] / im.shape[1])),
                        interpolation=cv2.INTER_AREA)
        canvas = np.zeros((tile, tile, 3), np.uint8)
        y0 = (tile - im.shape[0]) // 2
        canvas[y0:y0 + im.shape[0]] = im
        tiles.append(_caption(canvas, f"{name.split('_')[0]} {captions.get(name, name)[:34]}"))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def histogram_figure(before: np.ndarray, after: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, im, title in [(axes[0], before, "original"), (axes[1], after, "enhanced")]:
        for c, col in enumerate("bgr"):
            h = cv2.calcHist([im], [c], None, [256], [0, 256]).ravel()
            ax.plot(h, color=col, lw=1)
        ax.set_title(f"RGB histogram - {title}")
        ax.set_xlim(0, 255)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_stages(res: IPAResult, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, im in res.stages.items():
        f = out_dir / f"{name}.png"
        cv2.imwrite(str(f), _caption(im, res.captions.get(name, name)))
        files[name] = f
    sheet = out_dir.parent / "ipa_contact_sheet.png"
    cv2.imwrite(str(sheet), contact_sheet(res.stages, res.captions))
    files["contact_sheet"] = sheet
    hist = out_dir / "A2_histograms.png"
    histogram_figure(res.original, res.enhanced, hist)
    files["histograms"] = hist
    return files
