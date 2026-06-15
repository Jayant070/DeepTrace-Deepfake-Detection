import os
import cv2
import torch
import numpy as np
import tempfile
from collections import Counter
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from torchvision import transforms, models
from PIL import Image
from scipy import stats as scipy_stats

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH   = os.environ.get("MODEL_PATH", "mobilenetv3_celebdf_best.pth")
FRAME_SAMPLE = int(os.environ.get("FRAME_SAMPLE", 16))
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FAKE_IDX = 0
REAL_IDX = 1

# ── Analysis signal weights (must sum to 1.0) ─────────────────────────────────
# Weights reflect discriminative power for CelebDF-style face swaps.
# Appearance-based signals carry more weight than temporal motion signals.
TEMPORAL_WEIGHTS = {
    "blend_boundary":        0.15,   # face-swap compositing seam
    "channel_decorrelation": 0.15,   # RGB channel independence (GAN tell)
    "face_bg_mismatch":      0.12,   # face vs background colour/lighting
    "skin_texture":          0.13,   # GAN over-smooth skin micro-texture
    "chin_boundary":         0.12,   # jaw/chin blending artifact
    "gradient_direction":    0.10,   # GAN isotropic gradient fingerprint
    "eye_texture":           0.10,   # GAN eye region texture unnaturalness
    "colour_uniformity":     0.08,   # local colour over-smoothing
    "appearance_drift":      0.05,   # cross-frame identity tracking drift
}

# Blend weight between spatial CNN and temporal ensemble.
# Higher α = trust temporal more.
TEMPORAL_BLEND_ALPHA = 0.40

app = Flask(__name__)
CORS(app)

# ── Transform ─────────────────────────────────────────────────────────────────
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── Model loading ─────────────────────────────────────────────────────────────
def load_model(path):
    m = models.mobilenet_v3_large(weights=None)
    m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, 2)
    ckpt = torch.load(path, map_location=DEVICE)
    if isinstance(ckpt, dict):
        sd = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
    else:
        sd = ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.to(DEVICE).eval()
    return m

try:
    model = load_model(MODEL_PATH)
    MODEL_LOADED = True
    MODEL_ERROR  = None
    print(f"✅  Model loaded from '{MODEL_PATH}' on {DEVICE}")
    print(f"    Label mapping: index {FAKE_IDX}=FAKE, index {REAL_IDX}=REAL")
except Exception as e:
    model = None
    MODEL_LOADED = False
    MODEL_ERROR  = str(e)
    print(f"⚠️  Model not loaded: {e}")

# ── Frame extraction ──────────────────────────────────────────────────────────
def extract_frames(video_path, n=FRAME_SAMPLE):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, min(n, total), dtype=int)
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames

# ── Spatial inference ─────────────────────────────────────────────────────────
def predict_frames(frames, mdl):
    if not frames:
        return []
    tensors = torch.stack([val_transform(Image.fromarray(f)) for f in frames]).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(mdl(tensors), dim=1).cpu().numpy()

    for i, p in enumerate(probs):
        label = "FAKE" if p[FAKE_IDX] > 0.5 else "REAL"
        print(f"  Frame {i+1:2d}: fake={p[FAKE_IDX]:.3f}  real={p[REAL_IDX]:.3f}  → {label}")
    print(f"  Mean fake prob: {probs[:, FAKE_IDX].mean():.3f}")
    return probs

def video_level_vote(probs):
    labels     = ["FAKE" if p[FAKE_IDX] > 0.5 else "REAL" for p in probs]
    counts     = Counter(labels)
    label      = counts.most_common(1)[0][0]
    avg_fake   = float(np.mean([p[FAKE_IDX] for p in probs]))
    avg_real   = float(np.mean([p[REAL_IDX] for p in probs]))
    confidence = avg_fake if label == "FAKE" else avg_real
    return {
        "label":        label,
        "confidence":   round(confidence * 100, 2),
        "fake_votes":   counts.get("FAKE", 0),
        "real_votes":   counts.get("REAL", 0),
        "total_frames": len(probs),
        "avg_fake_prob": round(avg_fake * 100, 2),
        "avg_real_prob": round(avg_real * 100, 2),
        "frame_probs": [
            {"frame": i+1,
             "fake":  round(float(p[FAKE_IDX]) * 100, 1),
             "real":  round(float(p[REAL_IDX]) * 100, 1)}
            for i, p in enumerate(probs)
        ],
    }

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  ANALYSIS SIGNALS — all return score in [0,1] where 1 = more likely fake║
# ║                                                                          ║
# ║  IMPORTANT: CelebDF face-swaps inherit the real video's temporal        ║
# ║  properties (compression, motion, blur) because the swap is composited  ║
# ║  back into the original video stream. Classical temporal signals fail.  ║
# ║                                                                          ║
# ║  These signals target face-SWAP APPEARANCE artifacts instead:           ║
# ║  - Blending boundary artifacts at face edges                            ║
# ║  - Unnatural skin texture/colour statistics                             ║
# ║  - RGB channel correlation breakdown (GANs decouple channels)           ║
# ║  - Local contrast unnaturalness                                         ║
# ║  - Facial region vs background colour mismatch                          ║
# ║  - Gradient direction consistency (GAN smoothing artifacts)             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

def _face_roi(frame):
    """Upper-centre crop — the swapped face region in talking-head videos."""
    h, w = frame.shape[:2]
    y0, y1 = int(h * 0.10), int(h * 0.72)
    x0, x1 = int(w * 0.22), int(w * 0.78)
    return frame[y0:y1, x0:x1]

def _chin_boundary(frame):
    """Bottom edge of face — where blending artifacts are strongest."""
    h, w = frame.shape[:2]
    y0, y1 = int(h * 0.60), int(h * 0.78)
    x0, x1 = int(w * 0.25), int(w * 0.75)
    return frame[y0:y1, x0:x1]

def _background_roi(frame):
    """Corners — background region unaffected by face swap."""
    h, w = frame.shape[:2]
    tl = frame[:int(h*0.15), :int(w*0.20)]
    tr = frame[:int(h*0.15), int(w*0.80):]
    return np.concatenate([tl.reshape(-1,3), tr.reshape(-1,3)], axis=0)

def _eye_roi(frame):
    h, w = frame.shape[:2]
    y0, y1 = int(h * 0.15), int(h * 0.42)
    x0, x1 = int(w * 0.20), int(w * 0.80)
    return frame[y0:y1, x0:x1]

# ── Signal 1: Blending boundary artifact ────────────────────────────────────
# Face-swap compositing creates a sharp discontinuity at the face boundary.
# We detect this by measuring gradient magnitude spikes at the face perimeter
# vs the interior — a real face has smooth gradients, a swap has a seam.
def sig_blend_boundary(frames):
    scores = []
    for f in frames:
        h, w = f.shape[:2]
        gray = _gray(f).astype(np.float32)
        # Horizontal gradient
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        # Face boundary ring: thin strip around the face ROI
        y0f, y1f = int(h*0.10), int(h*0.72)
        x0f, x1f = int(h*0.22), int(h*0.78)   # intentional: same ratio on height
        x0f = int(w*0.22); x1f = int(w*0.78)
        ring_w = max(6, int(h * 0.025))
        # Outer ring of the face ROI
        boundary_mag = np.concatenate([
            mag[y0f:y0f+ring_w, x0f:x1f].flatten(),
            mag[y1f-ring_w:y1f, x0f:x1f].flatten(),
            mag[y0f:y1f, x0f:x0f+ring_w].flatten(),
            mag[y0f:y1f, x1f-ring_w:x1f].flatten(),
        ])
        # Interior (away from boundary)
        interior_mag = mag[y0f+ring_w*2:y1f-ring_w*2,
                          x0f+ring_w*2:x1f-ring_w*2].flatten()
        if interior_mag.size == 0 or boundary_mag.size == 0:
            scores.append(0.30)
            continue
        ratio = float(boundary_mag.mean() / (interior_mag.mean() + 1e-6))
        # Real faces: boundary/interior ratio ~1.2–2.5 (natural edges at jaw etc.)
        # Face swaps: ratio >3.0 (sharp composite seam) OR <1.0 (blurred boundary)
        seam_score    = float(np.clip((ratio - 2.5) / 2.0, 0.0, 1.0))
        blurred_score = float(np.clip((1.1 - ratio) / 1.1, 0.0, 1.0))
        scores.append(max(seam_score, blurred_score))
    return float(np.mean(scores)) if scores else 0.30

# ── Signal 2: RGB channel decorrelation ──────────────────────────────────────
# Natural skin colour has strong cross-channel correlations (R≈G≈B scaled by
# melanin). GAN generators synthesise each channel somewhat independently,
# breaking these natural inter-channel correlations.
def sig_channel_decorrelation(frames):
    scores = []
    for f in frames:
        roi = _face_roi(f).astype(np.float32)
        if roi.size == 0:
            scores.append(0.30)
            continue
        r = roi[:,:,0].flatten()
        g = roi[:,:,1].flatten()
        b = roi[:,:,2].flatten()
        try:
            rg_corr, _ = scipy_stats.pearsonr(r, g)
            rb_corr, _ = scipy_stats.pearsonr(r, b)
            gb_corr, _ = scipy_stats.pearsonr(g, b)
            # Real skin: all 3 correlations typically >0.85
            # GAN face: correlations drop, especially RB
            min_corr = min(rg_corr, rb_corr, gb_corr)
            mean_corr = (rg_corr + rb_corr + gb_corr) / 3.0
            # Low correlation = fake signal
            score = float(np.clip((0.88 - mean_corr) / 0.35, 0.0, 1.0))
        except Exception:
            score = 0.30
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.30

# ── Signal 3: Face-background colour mismatch ────────────────────────────────
# In a face swap, the synthesised face has different colour statistics than the
# original video's background (lighting, white balance shift). We measure the
# Lab colour distance between the face centre and the background.
def sig_face_bg_mismatch(frames):
    scores = []
    for f in frames:
        face = _face_roi(f)
        bg_pixels = _background_roi(f)
        if face.size == 0 or len(bg_pixels) == 0:
            scores.append(0.30)
            continue
        # Convert to Lab for perceptual colour distance
        face_lab = cv2.cvtColor(
            face.reshape(1, -1, 3).astype(np.uint8),
            cv2.COLOR_RGB2Lab
        ).reshape(-1, 3).astype(np.float32)
        # Sample background pixels
        bg_sample = bg_pixels[np.random.choice(len(bg_pixels),
                               min(500, len(bg_pixels)), replace=False)]
        bg_lab = cv2.cvtColor(
            bg_sample.reshape(1, -1, 3).astype(np.uint8),
            cv2.COLOR_RGB2Lab
        ).reshape(-1, 3).astype(np.float32)
        face_mean = face_lab.mean(axis=0)
        bg_mean   = bg_lab.mean(axis=0)
        # Perceptual distance in Lab space
        delta_e = float(np.sqrt(np.sum((face_mean - bg_mean)**2)))
        # Real video: face and bg share same illuminant → low ΔE (~5–20)
        # Face swap: swapped face from different source → higher ΔE (~25–60)
        score = float(np.clip((delta_e - 15.0) / 35.0, 0.0, 1.0))
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.30

# ── Signal 4: Skin texture local contrast (LBP proxy) ───────────────────────
# GAN-generated skin has characteristically low local binary pattern variance
# — it's too smooth and regular compared to real skin texture.
def sig_skin_texture(frames):
    scores = []
    for f in frames:
        roi  = _face_roi(f)
        gray = _gray(roi).astype(np.float32)
        if gray.size == 0:
            scores.append(0.30)
            continue
        # Local standard deviation in 7x7 patches — measures micro-texture
        kernel = np.ones((7,7), np.float32) / 49
        local_mean = cv2.filter2D(gray, -1, kernel)
        local_sq   = cv2.filter2D(gray**2, -1, kernel)
        local_var  = np.maximum(local_sq - local_mean**2, 0)
        local_std  = np.sqrt(local_var)
        mean_std = float(local_std.mean())
        std_std  = float(local_std.std())
        # Real skin micro-texture: mean local std ~8–22
        # GAN-smoothed skin: mean local std <6 (too smooth)
        smooth_score = float(np.clip((7.0 - mean_std) / 7.0, 0.0, 1.0))
        # Also check: very high uniformity (std of local stds is low for GAN)
        uniform_score = float(np.clip((3.0 - std_std) / 3.0, 0.0, 1.0))
        scores.append(0.55 * smooth_score + 0.45 * uniform_score)
    return float(np.mean(scores)) if scores else 0.30

# ── Signal 5: Chin/jaw blending inconsistency ────────────────────────────────
# The chin boundary is the hardest region to blend in face swaps. We measure
# gradient and colour discontinuities specifically at the jaw/chin region.
def sig_chin_boundary(frames):
    scores = []
    for f in frames:
        chin = _chin_boundary(f)
        if chin.size == 0 or chin.shape[0] < 4:
            scores.append(0.30)
            continue
        gray_chin = _gray(chin).astype(np.float32)
        # Measure horizontal gradient variance in chin strip
        gy = np.abs(np.diff(gray_chin.astype(np.float32), axis=0))
        if gy.size == 0:
            scores.append(0.30)
            continue
        # Row-by-row mean gradient — look for a spike row (the seam)
        row_grads = gy.mean(axis=1)
        if len(row_grads) < 2:
            scores.append(0.30)
            continue
        mean_g = row_grads.mean()
        max_g  = row_grads.max()
        # A seam shows as one row with much higher gradient than the rest
        spike_ratio = float(max_g / (mean_g + 1e-6))
        # Real faces: gentle variation ~1.5–3.0; swap seam: ratio >4.0
        score = float(np.clip((spike_ratio - 2.5) / 4.0, 0.0, 1.0))
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.30

# ── Signal 6: Gradient direction consistency ─────────────────────────────────
# GAN synthesis produces gradients that are more isotropic (equal in all
# directions) than real faces which have strong directional skin texture.
def sig_gradient_direction(frames):
    scores = []
    for f in frames:
        roi  = _face_roi(f)
        gray = _gray(roi).astype(np.float32)
        if gray.size == 0:
            scores.append(0.30)
            continue
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        # Only consider significant gradients
        threshold = np.percentile(mag, 70)
        mask = mag > threshold
        if mask.sum() < 100:
            scores.append(0.30)
            continue
        angles = np.arctan2(gy[mask], gx[mask])
        # Build histogram of gradient directions (8 bins)
        hist, _ = np.histogram(angles, bins=8, range=(-np.pi, np.pi))
        hist = hist.astype(np.float32) / (hist.sum() + 1e-6)
        # Entropy: real faces have directional preference → lower entropy
        # GAN faces: more isotropic → higher entropy
        entropy = float(-np.sum(hist * np.log(hist + 1e-9)))
        max_entropy = float(np.log(8))  # max for 8 bins
        norm_entropy = entropy / max_entropy
        # High entropy = isotropic = GAN-like
        score = float(np.clip((norm_entropy - 0.85) / 0.15, 0.0, 1.0))
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.30

# ── Signal 7: Eye region texture consistency ─────────────────────────────────
# Eyes are the hardest region for GANs to synthesize naturally. We measure
# cross-frame consistency of eye texture statistics — fake eyes are often
# either too consistent (static synthesis) or suddenly inconsistent.
def sig_eye_texture(frames):
    if len(frames) < 3:
        return 0.30
    eye_textures = []
    for f in frames:
        roi  = _eye_roi(f)
        gray = _gray(roi).astype(np.float32)
        if gray.size == 0:
            eye_textures.append(0.0)
            continue
        # Laplacian energy as texture measure
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        eye_textures.append(float(np.abs(lap).mean()))
    arr = np.array(eye_textures)
    mean_t = arr.mean()
    # CV of texture across frames
    cv_t = arr.std() / (mean_t + 1e-6)
    # Unusually low eye texture = over-smooth GAN eyes (real eyes: mean lap ~8–30)
    smooth_score  = float(np.clip((6.0 - mean_t) / 6.0, 0.0, 1.0))
    # High CV = eye texture flickering (synthesis inconsistency)
    erratic_score = float(np.clip((cv_t - 0.10) / 0.50, 0.0, 1.0))
    return 0.50 * smooth_score + 0.50 * erratic_score

# ── Signal 8: Local colour uniformity (skin over-smoothing) ──────────────────
# GAN generators tend to produce skin that is locally more uniform in colour
# than real skin, which has natural microvascular variation and pores.
def sig_colour_uniformity(frames):
    scores = []
    for f in frames:
        roi = _face_roi(f)
        if roi.size == 0:
            scores.append(0.30)
            continue
        # Measure local variance in each colour channel (5x5 patches)
        local_vars = []
        for ch in range(3):
            ch_f  = roi[:,:,ch].astype(np.float32)
            k     = np.ones((5,5), np.float32) / 25
            lmean = cv2.filter2D(ch_f, -1, k)
            lsq   = cv2.filter2D(ch_f**2, -1, k)
            lvar  = np.maximum(lsq - lmean**2, 0)
            local_vars.append(float(lvar.mean()))
        mean_local_var = float(np.mean(local_vars))
        # Real skin local colour variance: ~15–60 per channel
        # GAN skin: <10 (over-smoothed colour)
        score = float(np.clip((12.0 - mean_local_var) / 12.0, 0.0, 1.0))
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.30

# ── Signal 9: Cross-frame face appearance drift ───────────────────────────────
# Face swaps from different source videos may have slight appearance drift
# across frames due to imperfect identity tracking. We measure this as the
# variance of mean face-patch brightness/colour across the video.
def sig_appearance_drift(frames):
    if len(frames) < 3:
        return 0.30
    face_stats = []
    for f in frames:
        roi = _face_roi(f).astype(np.float32)
        if roi.size == 0:
            face_stats.append([0,0,0])
            continue
        face_stats.append([
            float(roi[:,:,0].mean()),
            float(roi[:,:,1].mean()),
            float(roi[:,:,2].mean()),
        ])
    arr = np.array(face_stats)  # shape [N, 3]
    # CV per channel
    cvs = arr.std(axis=0) / (arr.mean(axis=0) + 1e-6)
    mean_cv = float(cvs.mean())
    # Real video: face appearance is consistent → low CV (~0.01–0.06)
    # Face swap with tracking errors OR source mismatch → higher CV (>0.08)
    score = float(np.clip((mean_cv - 0.03) / 0.12, 0.0, 1.0))
    return score


# ── Orchestrate all temporal signals ─────────────────────────────────────────
def compute_temporal(frames):
    scores = {
        "frame_diff":            sig_frame_diff(frames),
        "blur_inconsistency":    sig_blur(frames),
        "color_shift":           sig_color(frames),
        "edge_inconsistency":    sig_edge(frames),
        "fft_spike":             sig_fft(frames),
        "face_region_variance":  sig_face_region_variance(frames),
        "compression_artifact":  sig_compression_artifact(frames),
        "eye_region_flicker":    sig_eye_region_flicker(frames),
        "saturation_anomaly":    sig_saturation_anomaly(frames),
    }
    t_score = sum(TEMPORAL_WEIGHTS[k] * scores[k] for k in TEMPORAL_WEIGHTS)

    if   t_score >= 0.50: verdict = "FAKE"
    elif t_score <= 0.40: verdict = "REAL"
    else:                  verdict = "UNCERTAIN"

    print(f"  Temporal score: {t_score:.3f}  → {verdict}")
    for k, v in scores.items():
        print(f"    {k:<26s}: {v:.3f}")

    return {
        "temporal_score":   round(t_score * 100, 2),
        "temporal_verdict": verdict,
        "signal_scores": {k: round(v * 100, 2) for k, v in scores.items()},
    }


# ── Fuse spatial CNN + temporal ensemble ─────────────────────────────────────
# When the CNN is very confident (>90%) we trust it more and reduce the
# temporal blend weight — this prevents a miscalibrated temporal signal from
# dragging down a clear spatial detection. When CNN confidence is low/medium,
# temporal gets full weight as a tiebreaker.
def fuse(spatial_result, temporal):
    spatial_fake  = spatial_result["avg_fake_prob"] / 100.0
    t_score_01    = temporal["temporal_score"] / 100.0

    # Dynamic alpha: CNN very confident → low temporal blend; uncertain → high blend
    cnn_confidence = max(spatial_fake, 1 - spatial_fake)
    if cnn_confidence >= 0.90:
        alpha = 0.20   # CNN dominant — only slight temporal nudge
    elif cnn_confidence >= 0.75:
        alpha = 0.30
    else:
        alpha = TEMPORAL_BLEND_ALPHA  # 0.40 — full temporal weight

    combined_fake = (1 - alpha) * spatial_fake + alpha * t_score_01
    combined_real = 1 - combined_fake
    label         = "FAKE" if combined_fake > 0.5 else "REAL"
    conf          = combined_fake if label == "FAKE" else combined_real

    sv = spatial_result["label"]
    tv = temporal["temporal_verdict"]
    if tv == "UNCERTAIN":  agreement = "temporal_uncertain"
    elif sv == tv:         agreement = "agree"
    else:                  agreement = "disagree"

    return {
        "fused_label":      label,
        "fused_confidence": round(conf * 100, 2),
        "fused_fake_prob":  round(combined_fake * 100, 2),
        "fused_real_prob":  round(combined_real * 100, 2),
        "agreement":        agreement,
        "alpha_used":       round(alpha, 2),
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/status")
def status():
    return jsonify({
        "model_loaded":  MODEL_LOADED,
        "device":        str(DEVICE),
        "model_path":    MODEL_PATH,
        "frame_sample":  FRAME_SAMPLE,
        "label_mapping": {"fake": FAKE_IDX, "real": REAL_IDX},
    })

@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": f"Model not loaded: {MODEL_ERROR}"}), 503

    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    video_file = request.files["video"]
    if video_file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    suffix = os.path.splitext(video_file.filename)[-1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        video_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        frames = extract_frames(tmp_path, FRAME_SAMPLE)
        if not frames:
            return jsonify({"error": "Could not extract frames from video"}), 422

        print(f"\n── CelebDF model ──────────────────────────")
        probs  = predict_frames(frames, model)
        result = video_level_vote(probs)

        print(f"\n── Temporal analysis ──────────────────────")
        temporal = compute_temporal(frames)

        fusion = fuse(result, temporal)

        print(f"\n── Result ─────────────────────────────────")
        print(f"  Spatial  : {result['label']}  ({result['confidence']}%)")
        print(f"  Temporal : {temporal['temporal_verdict']}  ({temporal['temporal_score']}%)")
        print(f"  Fused    : {fusion['fused_label']}  ({fusion['fused_confidence']}%)  [{fusion['agreement']}]")

        return jsonify({
            "filename":      video_file.filename,
            "label":         result["label"],
            "confidence":    result["confidence"],
            "fake_votes":    result["fake_votes"],
            "real_votes":    result["real_votes"],
            "total_frames":  result["total_frames"],
            "avg_fake_prob": result["avg_fake_prob"],
            "avg_real_prob": result["avg_real_prob"],
            "frame_probs":   result["frame_probs"],
            "temporal":      temporal,
            "fused":         fusion,
        })

    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    app.run(debug=True, port=5000)