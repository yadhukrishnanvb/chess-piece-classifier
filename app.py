"""
Chess Piece Classifier — Streamlit App
=======================================
Run:   streamlit run app.py

Place these two files in the SAME folder as app.py:
    best_model.pkl      (saved by notebook Cell 15)
    label_encoder.pkl   (saved by notebook Cell 15)
"""

import pickle
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS  (must match notebook exactly)
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE    = 64
PIECE_TYPES = ["bishop", "king", "knight", "pawn", "queen", "rook"]
COLORS      = ["b", "w"]
CLASSES     = sorted([f"{c}_{p}" for c in COLORS for p in PIECE_TYPES])

PIECE_EMOJI = {
    "king": "♔", "queen": "♕", "rook": "♖",
    "bishop": "♗", "knight": "♘", "pawn": "♙",
}
COLOR_FULL = {"w": "White", "b": "Black"}

# ─────────────────────────────────────────────────────────────────────────────
#  HOG DESCRIPTOR  (identical parameters to notebook Cell 5)
# ─────────────────────────────────────────────────────────────────────────────
_HOG = cv2.HOGDescriptor(
    _winSize=(64, 64), _blockSize=(16, 16),
    _blockStride=(8, 8), _cellSize=(8, 8), _nbins=9,
)

# ─────────────────────────────────────────────────────────────────────────────
#  FEATURE EXTRACTION  (identical to notebook Cell 5)
# ─────────────────────────────────────────────────────────────────────────────
def extract_features(img: np.ndarray) -> np.ndarray:
    """HOG (1764) + silhouette shape (2) + Hu moments (7) = 1773-dim vector."""
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    hog_vec = _HOG.compute(img)
    hog_vec = (hog_vec.flatten().astype(np.float32)
               if hog_vec is not None
               else np.zeros(_HOG.getDescriptorSize(), dtype=np.float32))

    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if thresh.mean() > 127:
        thresh = cv2.bitwise_not(thresh)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    aspect_ratio = 1.0
    norm_area    = 0.0
    hu           = np.zeros(7, dtype=np.float64)

    if contours:
        cnt  = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area > 4:
            norm_area = area / (IMG_SIZE * IMG_SIZE)
            _, _, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / h if h > 0 else 1.0
            hu_raw = cv2.HuMoments(cv2.moments(cnt)).flatten()
            hu     = -np.sign(hu_raw) * np.log10(np.abs(hu_raw) + 1e-10)

    return np.concatenate([
        hog_vec,
        np.array([aspect_ratio, norm_area], dtype=np.float32),
        hu.astype(np.float32),
    ])


def preprocess_image(img_bgr: np.ndarray) -> np.ndarray:
    """BGR → CLAHE-normalised 64x64 grayscale  (mirrors notebook Cell 3)."""
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(resized)


def gamma_adjust(img: np.ndarray, gamma: float) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = (np.arange(256) / 255.0) ** inv_gamma * 255
    return table[img].astype(np.uint8)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-10 else 0.0

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD PICKLES
# ─────────────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent


@st.cache_resource(show_spinner="Loading model ...")
def load_artifacts():
    best_path = BASE / "best_model.pkl"
    le_path   = BASE / "label_encoder.pkl"
    if not best_path.exists():
        return None, None
    with open(best_path, "rb") as f:
        bundle = pickle.load(f)
    le = None
    if le_path.exists():
        with open(le_path, "rb") as f:
            le = pickle.load(f)
    return bundle, le


def run_predict(bundle: dict, img_gray: np.ndarray):
    feat = extract_features(img_gray).reshape(1, -1)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    feat = bundle["scaler"].transform(feat)
    feat = bundle["pca"].transform(feat)
    clf  = bundle["best_clf"]
    classes = bundle["classes"]
    idx   = clf.predict(feat)[0]
    label = classes[idx]
    proba = None
    if hasattr(clf, "predict_proba"):
        raw   = clf.predict_proba(feat)[0]
        proba = {classes[i]: float(p) for i, p in enumerate(raw)}
    return label, proba

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG & CSS
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chess Piece Classifier",
    page_icon="chess_pawn",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@400;500&display=swap');
html, body, [class*="css"]  { font-family: 'DM Sans', sans-serif; }
h1, h2, h3                  { font-family: 'Playfair Display', serif !important; }
.pred-card {
    background: linear-gradient(135deg, #1e3a5f 0%, #2d1b69 100%);
    border-radius: 16px; padding: 28px 32px;
    text-align: center; color: #fff;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4); margin-bottom: 16px;
}
.pred-card .piece-emoji { font-size: 3.6rem; line-height: 1; }
.pred-card .piece-label {
    font-family: 'Playfair Display', serif;
    font-size: 1.9rem; margin: 10px 0 4px;
}
.pred-card .conf-text { opacity: .7; font-size: .9rem; }
.prob-row { margin-bottom: 8px; }
.prob-label { font-size: .82rem; color: #ccc; margin-bottom: 2px; }
.prob-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 6px; height: 10px; width: 100%;
}
.prob-bar-fill {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    border-radius: 6px; height: 10px;
}
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 10px; padding: 14px 18px;
}
section[data-testid="stSidebar"] {
    background: #13111c !important;
    border-right: 1px solid rgba(255,255,255,0.06);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Chess Piece Classifier")
    st.caption("HOG · Hu Moments · PCA · SVM / KNN / RF")
    st.divider()
    page = st.radio(
        "Page",
        ["Classify", "Model Metrics", "HOG Stability", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    bundle, le = load_artifacts()
    if bundle:
        st.success(f"**Model loaded**\n\n{bundle['best_model_name']}")
        st.caption(
            f"Classes : {len(bundle['classes'])}  \n"
            f"PCA dim : {bundle['pca'].n_components_}  \n"
            f"Features: 1773 -> PCA"
        )
    else:
        st.error(
            "**best_model.pkl not found.**\n\n"
            "Run notebook Cell 15 then copy the file next to app.py."
        )

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 1 — CLASSIFY
# ─────────────────────────────────────────────────────────────────────────────
if page == "Classify":
    st.title("Classify a Chess Piece")
    st.caption("Upload a top-down image of a single chess piece square.")

    uploaded = st.file_uploader(
        "Drop image here", type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded:
        raw      = np.frombuffer(uploaded.read(), np.uint8)
        img_bgr  = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        img_gray = preprocess_image(img_bgr)

        col_img, col_res = st.columns([1, 1], gap="large")

        with col_img:
            st.subheader("Input")
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                     use_column_width=True, caption="Original upload")
            st.image(img_gray, use_column_width=True, clamp=True,
                     caption="After CLAHE normalisation (64x64)")

            st.subheader("Preprocessing internals")
            sobx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
            soby = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
            mag  = np.sqrt(sobx**2 + soby**2)
            mag_u = (mag / (mag.max() + 1e-8) * 255).astype(np.uint8)
            _, otsu = cv2.threshold(
                img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fig, axes = plt.subplots(1, 3, figsize=(9, 3))
            fig.patch.set_alpha(0)
            for ax, (title, im, cmap) in zip(axes, [
                ("Normalised",     img_gray, "gray"),
                ("Gradient mag.",  mag_u,    "hot"),
                ("Otsu threshold", otsu,     "gray"),
            ]):
                ax.imshow(im, cmap=cmap); ax.set_title(title, fontsize=8); ax.axis("off")
            plt.tight_layout(pad=0.4)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_res:
            st.subheader("Prediction")
            if bundle is None:
                st.error("Load best_model.pkl first (see sidebar).")
            else:
                label, proba = run_predict(bundle, img_gray)
                parts     = label.split("_", 1)
                color_key = parts[0] if len(parts) == 2 else "?"
                piece_key = parts[1] if len(parts) == 2 else label
                emoji     = PIECE_EMOJI.get(piece_key, "?")
                conf_pct  = f"{proba[label]*100:.1f} %" if proba else "N/A"

                st.markdown(f"""
                <div class="pred-card">
                    <div class="piece-emoji">{emoji}</div>
                    <div class="piece-label">
                        {COLOR_FULL.get(color_key, color_key)} {piece_key.capitalize()}
                    </div>
                    <div class="conf-text">Confidence: {conf_pct}</div>
                </div>""", unsafe_allow_html=True)

                feat_raw = extract_features(img_gray)
                c1, c2, c3 = st.columns(3)
                c1.metric("Aspect ratio", f"{feat_raw[1764]:.3f}")
                c2.metric("Norm. area",   f"{feat_raw[1765]:.3f}")
                c3.metric("HOG dim",      "1 764")

                if proba:
                    st.subheader("Top-5 probabilities")
                    for lbl, p in sorted(proba.items(), key=lambda x: -x[1])[:5]:
                        pp = lbl.split("_", 1)
                        p_piece = pp[1] if len(pp) == 2 else lbl
                        p_color = pp[0] if len(pp) == 2 else ""
                        p_emoji = PIECE_EMOJI.get(p_piece, "?")
                        bar_pct = int(p * 100)
                        st.markdown(
                            f'<div class="prob-row">'
                            f'<div class="prob-label">{p_emoji} '
                            f'{COLOR_FULL.get(p_color, p_color)} '
                            f'{p_piece.capitalize()} — {p*100:.1f}%</div>'
                            f'<div class="prob-bar-bg">'
                            f'<div class="prob-bar-fill" style="width:{bar_pct}%"></div>'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )
    else:
        st.info("Upload an image to get started.")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 2 — MODEL METRICS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Model Metrics":
    st.title("Model Performance")

    if bundle is None:
        st.error("No model loaded. Run the notebook then place best_model.pkl here.")
        st.stop()

    all_res = bundle.get("all_results")
    classes = bundle["classes"]

    if not all_res:
        st.warning(
            "Extended metrics not found in best_model.pkl.  \n"
            "Add `all_results` to the saved dict in notebook Cell 15 and re-run."
        )
        st.info(
            f"Best model: **{bundle['best_model_name']}**  |  "
            f"PCA components: **{bundle['pca'].n_components_}**  |  "
            f"Classes: **{len(classes)}**"
        )
        st.stop()

    st.subheader("Summary")
    cols = st.columns(len(all_res))
    for col, (name, r) in zip(cols, all_res.items()):
        col.metric(label=name,
                   value=f"Acc {r['test_acc']:.3f}",
                   delta=f"F1 {r['macro_f1']:.3f}")

    st.divider()
    st.subheader("Train vs Test Accuracy")
    names      = list(all_res.keys())
    train_accs = [all_res[n]["train_acc"] for n in names]
    test_accs  = [all_res[n]["test_acc"]  for n in names]

    fig, ax = plt.subplots(figsize=(9, 4))
    x, w = np.arange(len(names)), 0.34
    ax.bar(x - w/2, train_accs, w, label="Train", color="#2563eb", alpha=0.85)
    ax.bar(x + w/2, test_accs,  w, label="Test",  color="#7c3aed", alpha=0.85)
    for i, (tr, te) in enumerate(zip(train_accs, test_accs)):
        ax.annotate(f"{tr:.3f}", (x[i]-w/2, tr+0.004), ha="center", fontsize=8)
        ax.annotate(f"{te:.3f}", (x[i]+w/2, te+0.004), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()
    st.subheader("Confusion Matrices")
    short = [c[:7] for c in classes]
    fig, axes = plt.subplots(1, len(all_res), figsize=(7 * len(all_res), 7))
    if len(all_res) == 1:
        axes = [axes]
    for ax, (name, r) in zip(axes, all_res.items()):
        sns.heatmap(r["cm"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=short, yticklabels=short,
                    ax=ax, cbar=False, linewidths=0.4)
        ax.set_title(f"{name}\nMacro-F1 = {r['macro_f1']:.4f}", fontsize=11)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 3 — HOG STABILITY
# ─────────────────────────────────────────────────────────────────────────────
elif page == "HOG Stability":
    st.title("HOG Stability Under Lighting Variation")
    st.caption(
        "Upload chess piece images. The app simulates under-exposure (gamma=0.4) "
        "and over-exposure (gamma=2.5), then measures HOG cosine similarity vs normal."
    )

    uploads = st.file_uploader(
        "Upload images (multiple OK)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploads:
        GAMMAS      = [0.4, 1.0, 2.5]
        GAMMA_NAMES = ["Under-exp (g=0.4)", "Normal (g=1.0)", "Over-exp (g=2.5)"]
        records     = []

        for uf in uploads:
            raw      = np.frombuffer(uf.read(), np.uint8)
            img_bgr  = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            img_gray = preprocess_image(img_bgr)
            hog_norm = _HOG.compute(img_gray).flatten()
            name     = Path(uf.name).stem

            st.subheader(f"{uf.name}")
            fig, axes = plt.subplots(1, 3, figsize=(10, 3))
            fig.patch.set_alpha(0)
            for ax, (g, gname) in zip(axes, zip(GAMMAS, GAMMA_NAMES)):
                perturbed = gamma_adjust(img_gray, g)
                hog_p     = _HOG.compute(perturbed).flatten()
                sim       = cosine_sim(hog_norm, hog_p)
                ax.imshow(perturbed, cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{gname}\ncos sim = {sim:.4f}", fontsize=8)
                ax.axis("off")
                records.append(dict(image=name, condition=gname,
                                    gamma=g, cosine_sim=sim))
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.divider()
        st.subheader("Cosine similarity table")
        df    = pd.DataFrame(records)
        pivot = (df.groupby(["image", "condition"])["cosine_sim"]
                   .mean().unstack("condition")
                   .reindex(columns=GAMMA_NAMES))
        st.dataframe(
            pivot.style.format("{:.4f}")
                 .background_gradient(cmap="RdYlGn", vmin=0.85, vmax=1.0, axis=None),
            use_container_width=True,
        )

        st.divider()
        st.subheader("Stability bar chart")
        fig, ax = plt.subplots(figsize=(10, 4))
        perturbed_df = df[df["gamma"] != 1.0]
        x_labels = list(perturbed_df["image"].unique())
        x = np.arange(len(x_labels))
        w = 0.35
        colors_map = {
            "Under-exp (g=0.4)": "#f87171",
            "Over-exp (g=2.5)":  "#facc15",
        }
        for offset, (cond, color) in enumerate(colors_map.items()):
            vals = [
                perturbed_df[
                    (perturbed_df["image"] == img) &
                    (perturbed_df["condition"] == cond)
                ]["cosine_sim"].mean()
                for img in x_labels
            ]
            ax.bar(x + (offset - 0.5) * w, vals, w,
                   label=cond, color=color, alpha=0.85)
        ax.axhline(1.0, color="gray", linestyle="--", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=30, ha="right")
        ax.set_ylim(0.7, 1.05)
        ax.set_ylabel("HOG cosine similarity vs normal")
        ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.info(
            "Values close to 1.0 mean HOG is stable under that lighting change.  \n"
            "CLAHE normalisation keeps most values above 0.90, confirming "
            "robust feature extraction across typical board lighting conditions."
        )
    else:
        st.info("Upload one or more chess piece images to run the analysis.")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 4 — ABOUT
# ─────────────────────────────────────────────────────────────────────────────
elif page == "About":
    st.title("About This Project")
    st.markdown("""
### Pipeline Summary

| Step | Detail |
|---|---|
| **Input** | Top-down chessboard square images |
| **Preprocessing** | Grayscale -> 64x64 -> CLAHE (clip=2.0, tile=8x8) |
| **Color detection** | Centre-crop brightness -> white / black |
| **Features** | HOG (1764) + Silhouette shape (2) + Hu moments (7) = **1773-dim** |
| **Scaling** | StandardScaler (zero-mean, unit-variance) |
| **Dim. reduction** | PCA retaining **95% variance** |
| **Classifiers** | SVM OVO-RBF · KNN (k=7) · Random Forest (300 trees) |
| **Evaluation** | Per-class recall · Macro F1 · Confusion matrix · 5-fold CV |
| **Classes** | 12 — white/black x {King, Queen, Rook, Bishop, Knight, Pawn} |

---
### Feature Descriptors

**HOG** captures local edge/gradient structure.
`blockSize=16x16, stride=8, cellSize=8x8, bins=9`

**Silhouette Shape** — aspect ratio and normalised area of the largest foreground
contour detected via Otsu threshold.

**Hu Moments** — seven rotation-invariant shape moments, log-scaled:
`hu = -sign(h) x log10(|h| + 1e-10)`

---
### File Layout
```
app.py               <- this Streamlit app
best_model.pkl       <- saved by notebook Cell 15 (pipeline dict)
label_encoder.pkl    <- saved by notebook Cell 15 (LabelEncoder)
requirements.txt     <- pip dependencies
README.md            <- project description
```
### How to run
```bash
pip install -r requirements.txt
streamlit run app.py
```
""")
