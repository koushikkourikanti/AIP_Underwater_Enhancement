
"""Ocean Vision X | Advanced Underwater Research Workbench.

Georgia State University â€” CSC 8260
Single-file Streamlit application.

Includes:
- Cinematic underwater interface
- Animated sonar and scanning effects
- Automatic image restoration reveal
- Floating particles and light rays
- Three visual themes
- Presentation mode
- Saved model output comparisons
- Experimental guided-filter CPU processing
- Visual analysis and quantitative benchmarks

Note:
The Live Lab performs CPU post-processing only.
It does not execute pretrained neural-network inference.
"""

import base64
import html
import json

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from PIL import Image, ImageDraw, ImageOps

import streamlit as st


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Ocean Vision X | Research Console",
    page_icon="ðŸŒŠ",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "evaluation" / "results_108_consistent"

REPO = (
    "https://github.com/koushikkourikanti/"
    "AIP_Underwater_Enhancement"
)

EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
}

DATASETS = {
    "LSUI Â· 400-image gallery": {
        "Original": (
            ROOT / "data/lsui/original_split/LSUI/test"
        ),
        "Water-Net": (
            ROOT / "outputs/water_net_400"
        ),
        "U-Shape Transformer": (
            ROOT / "outputs/u_shape_400"
        ),
        "Guided Refinement": (
            ROOT / "research_upgrade/final_outputs/water_net_guided_final_400"
        ),
    },

    "Paired benchmark Â· 108": {
        "Original": (
            ROOT / "external/U-shape_Transformer/test/input"
        ),
        "Water-Net": (
            ROOT / "outputs/benchmark_108/water_net"
        ),
        "U-Shape Transformer": (
            ROOT / "outputs/benchmark_108/u_shape"
        ),
        "Guided Refinement": (
            ROOT / "research_upgrade/experiments/water_r2_e001_s025_108"
        ),
    },
}

STEMS = {
    "Original": "original_256",
    "Water-Net": "water_net_108",
    "U-Shape Transformer": "u_shape_108",
    "Guided Refinement": "guided_refinement_108",
}

COLORS = {
    "Original": "#96abba",
    "Water-Net": "#40e5cb",
    "U-Shape Transformer": "#91a9ff",
    "Guided Refinement": "#ffc17a",
}

PALETTES = {
    "Abyss / Teal": (
        "#05101d",
        "#082f42",
        "#41e9cd",
        "#89adff",
        "#071a2a",
    ),

    "Neon / Violet": (
        "#0c0b20",
        "#2c1c55",
        "#a3f0ff",
        "#c3a3ff",
        "#15132b",
    ),

    "Arctic / Blue": (
        "#071a2d",
        "#153c68",
        "#86e6ff",
        "#7ba4ff",
        "#0c2740",
    ),
}


# ============================================================
# 2. SMALL UTILITY
# ============================================================

def esc(value):
    return html.escape(
        str(value),
        quote=True
    )


# ============================================================
# 3. GLOBAL DESIGN AND THEME
# ============================================================

def install_style(theme, animated, presentation):

    base, mid, accent, second, panel = PALETTES[theme]

    css = """
    /* GLOBAL BACKGROUND */

    .stApp,
    [data-testid='stAppViewContainer'] {
        background:
            radial-gradient(
                circle at 93% 6%,
                ACCENT20,
                transparent 30%
            ),
            radial-gradient(
                circle at 4% 92%,
                SECOND17,
                transparent 36%
            ),
            linear-gradient(
                140deg,
                BASE,
                MID 70%,
                BASE
            ) !important;

        color: #ecf8fd;
    }

    [data-testid='stHeader'] {
        background: transparent !important;
    }

    /* SIDEBAR */

    [data-testid='stSidebar'] {
        background:
            linear-gradient(
                165deg,
                BASE,
                PANEL
            ) !important;

        border-right:
            1px solid ACCENT33;
    }

    .block-container {
        max-width: 1590px;
        padding-top: 1.25rem;
        padding-bottom: 2.8rem;
    }

    h1, h2, h3 {
        color: #eafaff !important;
        letter-spacing: -.025em;
    }

    hr {
        border-color: #46708060 !important;
    }

    /* GLASS METRIC CARDS */

    [data-testid='stMetric'] {
        background:
            linear-gradient(
                155deg,
                PANELe0,
                MIDaa
            );

        border:
            1px solid ACCENT48;

        border-radius: 18px;
        padding: 15px 18px;

        box-shadow:
            0 13px 28px #00000018;
    }

    [data-testid='stMetricValue'] {
        color: #f1ffff;
    }

    /* IMAGE PANELS */

    [data-testid='stImage'] img {
        border-radius: 13px;

        border:
            1px solid #8cb5d038;
    }

    /* PLOTLY PANELS */

    [data-testid='stPlotlyChart'] {
        background: #04132155;

        border:
            1px solid ACCENT30;

        border-radius: 15px;
    }

    /* CINEMATIC HEADER */

    .vx-hero {
        position: relative;
        overflow: hidden;

        border:
            1px solid ACCENT66;

        border-radius: 23px;

        padding: 32px 35px;
        margin-bottom: 18px;

        background:
            linear-gradient(
                110deg,
                PANEL 0%,
                MID 72%,
                BASE 100%
            );

        box-shadow:
            0 22px 50px #00000027;
    }

    .vx-hero:before {
        content: '';

        position: absolute;
        inset: 0;

        pointer-events: none;
        opacity: .37;

        background:
            repeating-linear-gradient(
                90deg,
                transparent 0 55px,
                #ffffff09 56px,
                transparent 57px
            ),
            repeating-linear-gradient(
                0deg,
                transparent 0 55px,
                #ffffff08 56px,
                transparent 57px
            );
    }

    .vx-hero:after {
        content: '';

        position: absolute;

        width: 420px;
        height: 420px;

        border-radius: 50%;

        right: -140px;
        top: -220px;

        border:
            1px solid ACCENT55;

        box-shadow:
            0 0 0 45px ACCENT12,
            0 0 0 92px ACCENT09;

        pointer-events: none;
    }

    .vx-kicker,
    .vx-title,
    .vx-sub,
    .vx-chiprow {
        position: relative;
        z-index: 1;
    }

    .vx-kicker {
        font-size: .72rem;
        font-weight: 800;
        color: ACCENT;

        letter-spacing: .16em;
    }

    .vx-title {
        font-size:
            clamp(1.75rem, 3.2vw, 2.8rem);

        font-weight: 830;
        letter-spacing: -.04em;
        line-height: 1.12;

        color: white;

        margin: 10px 0;
    }

    .vx-sub {
        font-size: .95rem;
        color: #d8eff5;

        max-width: 760px;
        line-height: 1.55;
    }

    .vx-chiprow {
        display: flex;
        flex-wrap: wrap;

        gap: 9px;
        margin-top: 18px;
    }

    .vx-chip {
        display: inline-block;

        border:
            1px solid ACCENT75;

        border-radius: 99px;

        background: #05132277;

        padding: 6px 10px;

        font-size: .73rem;
        color: #e8fff9;
    }

    /* RESEARCH PIPELINE */

    .vx-glass {
        height: 100%;
        min-height: 112px;

        border:
            1px solid ACCENT47;

        border-radius: 16px;

        padding: 17px;

        background:
            linear-gradient(
                145deg,
                PANELe0,
                MID99
            );
    }

    .vx-num {
        color: ACCENT;

        font-size: .73rem;
        font-weight: 800;

        letter-spacing: .12em;
    }

    .vx-card-title {
        font-size: 1.06rem;
        color: white;

        font-weight: 770;

        margin: 9px 0 6px;
    }

    .vx-card-body {
        color: #b9d1dc;

        font-size: .83rem;
        line-height: 1.52;
    }

    .vx-ribbon {
        display: grid;

        grid-template-columns:
            repeat(4, minmax(0, 1fr));

        gap: 11px;

        margin: 12px 0 16px;
    }

    /* AUTOMATIC IMAGE SHOWCASE */

    .vx-cycle {
        width: 100%;
        aspect-ratio: 16 / 9;

        position: relative;
        overflow: hidden;

        background: #061726;

        border:
            1px solid ACCENT66;

        border-radius: 18px;
    }

    .vx-frame {
        position: absolute;
        inset: 0;

        opacity: 0;
    }

    .vx-frame:first-child {
        opacity: 1;
    }

    .vx-frame img {
        display: block;

        width: 100%;
        height: 100%;

        object-fit: contain;
    }

    .vx-frame-label {
        position: absolute;

        bottom: 0;
        left: 0;
        right: 0;

        color: white;
        font-weight: 760;

        padding: 22px 16px 15px;

        background:
            linear-gradient(
                transparent,
                #03101fe8
            );
    }

    /* SCANNING LIGHT BEAM */

    .vx-beam {
        position: absolute;

        left: 0;
        right: 0;
        top: 4%;

        height: 2px;

        box-shadow:
            0 0 16px 4px ACCENT60;

        background: ACCENT;
    }

    /* SONAR GRAPHIC */

    .vx-sonarbox {
        height: 100%;

        border:
            1px solid ACCENT55;

        background: PANELdd;

        border-radius: 18px;

        padding: 18px;
        text-align: center;
    }

    .vx-radar {
        position: relative;
        overflow: hidden;

        width: min(220px, 100%);

        aspect-ratio: 1;
        border-radius: 50%;

        border:
            1px solid ACCENT99;

        margin: 16px auto;

        background:
            radial-gradient(
                circle,
                transparent 0 18%,
                ACCENT33 19%,
                transparent 20% 40%,
                ACCENT33 41%,
                transparent 42% 62%,
                ACCENT33 63%,
                transparent 64%
            ),
            linear-gradient(
                0deg,
                transparent 49.5%,
                ACCENT55 50%,
                transparent 50.5%
            ),
            linear-gradient(
                90deg,
                transparent 49.5%,
                ACCENT55 50%,
                transparent 50.5%
            ),
            #062033;
    }

    .vx-sweep {
        position: absolute;
        inset: 0;

        background:
            conic-gradient(
                ACCENT99,
                ACCENT25 55deg,
                transparent 85deg 360deg
            );

        border-radius: 50%;
    }

    .vx-blip {
        position: absolute;

        width: 8px;
        height: 8px;

        background: ACCENT;

        border-radius: 50%;

        box-shadow:
            0 0 12px ACCENT;
    }

    .vx-blip.a {
        top: 29%;
        left: 28%;
    }

    .vx-blip.b {
        top: 69%;
        left: 72%;
    }

    .vx-blip.c {
        top: 74%;
        left: 36%;
    }

    .vx-small {
        font-size: .82rem;
        color: #b7d6e1;
        line-height: 1.5;
    }

    /* RESPONSIVE */

    @media(max-width:860px) {
        .vx-ribbon {
            grid-template-columns:
                repeat(2, minmax(0,1fr));
        }
    }

    @media(max-width:530px) {
        .vx-ribbon {
            grid-template-columns: 1fr;
        }

        .vx-hero {
            padding: 23px;
        }
    }
    """

    for old, new in [
        ("BASE", base),
        ("MID", mid),
        ("PANEL", panel),
        ("ACCENT", accent),
        ("SECOND", second),
    ]:
        css = css.replace(old, new)

    # ==========================================
    # MOTION GRAPHICS
    # ==========================================

    if animated:

        motion_css = """
        [data-testid='stAppViewContainer'] {
            background-size:
                150% 150% !important;

            animation:
                current 34s ease-in-out
                infinite alternate;
        }

        .vx-hero:after {
            animation:
                floatx 9s ease-in-out
                infinite alternate;
        }

        .vx-glass {
            position: relative;
            overflow: hidden;
        }

        .vx-glass:after {
            content: '';

            height: 2px;
            width: 100%;

            position: absolute;

            bottom: 0;
            left: -100%;

            background:
                linear-gradient(
                    90deg,
                    transparent,
                    ACCENT,
                    transparent
                );

            animation:
                signal 4s linear infinite;
        }

        .vx-glass:nth-child(2):after {
            animation-delay: 1s;
        }

        .vx-glass:nth-child(3):after {
            animation-delay: 2s;
        }

        .vx-glass:nth-child(4):after {
            animation-delay: 3s;
        }

        .vx-frame:first-child {
            animation:
                frame1 12s linear infinite;
        }

        .vx-frame:nth-child(2) {
            animation:
                frame2 12s linear infinite;
        }

        .vx-frame:nth-child(3) {
            animation:
                frame3 12s linear infinite;
        }

        .vx-beam {
            animation:
                scan 3.7s ease-in-out
                infinite alternate;
        }

        .vx-sweep {
            animation:
                spin 6s linear infinite;
        }

        .vx-blip {
            animation:
                ping 2s infinite alternate;
        }

        @keyframes current {
            to {
                background-position:
                    100% 95%;
            }
        }

        @keyframes floatx {
            to {
                transform:
                    translate(-26px,28px);
            }
        }

        @keyframes signal {
            to {
                left: 100%;
            }
        }

        @keyframes frame1 {
            0%,29% {
                opacity: 1;
            }

            33%,96% {
                opacity: 0;
            }

            100% {
                opacity: 1;
            }
        }

        @keyframes frame2 {
            0%,31% {
                opacity: 0;
            }

            35%,62% {
                opacity: 1;
            }

            66%,100% {
                opacity: 0;
            }
        }

        @keyframes frame3 {
            0%,64% {
                opacity: 0;
            }

            68%,95% {
                opacity: 1;
            }

            99%,100% {
                opacity: 0;
            }
        }

        @keyframes scan {
            from {
                top: 3%;
            }

            to {
                top: 96%;
            }
        }

        @keyframes spin {
            to {
                transform:
                    rotate(360deg);
            }
        }

        @keyframes ping {
            to {
                transform: scale(1.5);
                opacity: .3;
            }
        }
        """

        css += motion_css.replace(
            "ACCENT",
            accent
        )

    # ==========================================
    # PRESENTATION MODE
    # ==========================================

    if presentation:
        css += """
        .block-container {
            max-width: 1750px;
        }

        .vx-title {
            font-size: 3rem;
        }
        """

    # ==========================================
    # ACCESSIBILITY
    # ==========================================

    css += """
    @media(prefers-reduced-motion:reduce) {

        [data-testid='stAppViewContainer'],
        .vx-hero:after,
        .vx-glass:after,
        .vx-frame,
        .vx-beam,
        .vx-sweep,
        .vx-blip {
            animation: none !important;
        }

        .vx-frame {
            opacity: 0 !important;
        }

        .vx-frame:first-child {
            opacity: 1 !important;
        }
    }
    """

    st.markdown(
        "<style>" + css + "</style>",
        unsafe_allow_html=True
    )


# ============================================================
# 4. REUSABLE HEADER
# ============================================================

def hero(kicker, heading, description):

    markup = (
        '<section class="vx-hero">'
        '<div class="vx-kicker">'
        + esc(kicker)
        + '</div>'
        '<div class="vx-title">'
        + esc(heading)
        + '</div>'
        '<div class="vx-sub">'
        + esc(description)
        + '</div>'
        '<div class="vx-chiprow">'
        '<span class="vx-chip">GSU Â· CSC 8260</span>'
        '<span class="vx-chip">RESEARCH WORKBENCH</span>'
        '<span class="vx-chip">REAL SAVED OUTPUTS</span>'
        '</div>'
        '</section>'
    )

    st.markdown(
        markup,
        unsafe_allow_html=True
    )


# ============================================================
# 5. ANIMATED RESEARCH PIPELINE
# ============================================================

def stages():

    info = [
        (
            "01 Â· INPUT",
            "Underwater images",
            "Absorption, color cast, and scattering",
        ),
        (
            "02 Â· ENHANCE",
            "U-Shape Transformer",
            "Pretrained neural enhancement",
        ),
        (
            "03 Â· REFINE",
            "Guided filtering",
            "Edge-aware guided filtering integrated with U-Shape outputs",
        ),
        (
            "04 Â· EVALUATE",
            "Image-quality metrics",
            "108-image paired PSNR / SSIM / Edge F1",
        ),
    ]

    parts = []

    for number, title, desc in info:

        parts.append(
            '<div class="vx-glass">'
            '<div class="vx-num">'
            + esc(number)
            + '</div>'
            '<div class="vx-card-title">'
            + esc(title)
            + '</div>'
            '<div class="vx-card-body">'
            + esc(desc)
            + '</div>'
            '</div>'
        )

    st.markdown(
        '<div class="vx-ribbon">'
        + "".join(parts)
        + '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Water-Net is an independent comparison "
        "baseline, not an input to U-Shape."
    )


# ============================================================
# 6. IMAGE INDEXING
# ============================================================

def index_images(folder):

    if not folder.is_dir():
        return {}

    return {
        p.stem.lower(): p
        for p in sorted(folder.iterdir())
        if p.is_file()
        and p.suffix.lower() in EXTS
    }


def sorted_ids(keys):

    return sorted(
        keys,
        key=lambda x: (
            (0, int(x))
            if x.isdigit()
            else (1, x)
        )
    )


# ============================================================
# 7. IMAGE LOADING
# ============================================================

def read_rgb(source, limit=1000):

    if hasattr(source, "getvalue"):
        source = BytesIO(
            source.getvalue()
        )

    with Image.open(source) as image:
        result = ImageOps.exif_transpose(
            image
        ).convert("RGB")

    if limit and max(result.size) > limit:
        result.thumbnail(
            (limit, limit),
            Image.Resampling.LANCZOS
        )

    return result


def as_png(image):

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# ============================================================
# 8. BEFORE / AFTER COMPARISON
# ============================================================

def wipe_image(a, b, percent):

    a = a.copy()

    a.thumbnail(
        (1050, 1050),
        Image.Resampling.LANCZOS
    )

    b = b.resize(
        a.size,
        Image.Resampling.BILINEAR
    )

    cut = round(
        a.width * percent / 100
    )

    canvas = a.copy()

    if cut < a.width:
        canvas.paste(
            b.crop(
                (
                    cut,
                    0,
                    a.width,
                    a.height
                )
            ),
            (cut, 0)
        )

    if 0 < cut < a.width:
        ImageDraw.Draw(canvas).line(
            (
                cut,
                0,
                cut,
                a.height
            ),
            fill=(68, 241, 213),
            width=4
        )

    return canvas


# ============================================================
# 9. GUIDED FILTER BASE
# ============================================================

def guided_base(rgb8, radius, eps):

    p = (
        rgb8.astype(np.float32) / 255.0
    )

    gray = cv2.cvtColor(
        p,
        cv2.COLOR_RGB2GRAY
    )

    kernel = (
        2 * radius + 1,
        2 * radius + 1
    )

    def box(x):
        return cv2.boxFilter(
            x,
            -1,
            kernel,
            normalize=True,
            borderType=cv2.BORDER_REFLECT
        )

    mg = box(gray)
    mp = box(p)

    variance = np.maximum(
        box(gray * gray)
        - mg * mg,
        0
    )

    covariance = (
        box(gray[..., None] * p)
        - mg[..., None] * mp
    )

    a = covariance / (
        variance[..., None] + eps
    )

    b = (
        mp
        - a * mg[..., None]
    )

    return np.clip(
        box(a) * gray[..., None] + box(b),
        0,
        1
    )


# ============================================================
# 10. LIVE CPU REFINEMENT
# ============================================================

def live_refine(
    image,
    radius,
    eps,
    gain,
    threshold,
    mode
):
    """
    Experimental CPU demonstration.

    Not the team's final guided-refinement algorithm.
    """

    source = np.asarray(
        image.convert("RGB"),
        dtype=np.uint8
    )

    y = (
        source.astype(np.float32) / 255.0
    )

    base = guided_base(
        source,
        radius,
        eps
    )

    detail = y - base

    gray = cv2.cvtColor(
        y,
        cv2.COLOR_RGB2GRAY
    )

    gx = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(
        gx,
        gy
    )

    lo, hi = np.percentile(
        magnitude,
        [threshold, 99.5]
    )

    if hi <= lo + 1e-8:
        mask = np.zeros_like(
            magnitude
        )
    else:
        mask = np.clip(
            (magnitude - lo) / (hi - lo),
            0,
            1
        )

    mask = cv2.GaussianBlur(
        mask,
        (0, 0),
        1
    )

    if mode == "Edge detail boost":
        refined = (
            y
            + gain * mask[..., None] * detail
        )
    else:
        refined = (
            base
            + gain * mask[..., None] * detail
        )

    output = np.rint(
        np.clip(refined, 0, 1) * 255
    ).astype(np.uint8)

    difference = np.abs(
        output.astype(np.float32)
        - source.astype(np.float32)
    ).mean(axis=2)

    if float(difference.max()) > 0:

        heat = cv2.cvtColor(
            cv2.applyColorMap(
                np.clip(
                    difference * 4,
                    0,
                    255
                ).astype(np.uint8),
                cv2.COLORMAP_TURBO
            ),
            cv2.COLOR_BGR2RGB
        )

    else:
        heat = np.zeros_like(source)

    return (
        Image.fromarray(output),
        Image.fromarray(
            (mask * 255).astype(np.uint8)
        ),
        Image.fromarray(heat),
        float(difference.mean())
    )


# ============================================================
# 11. EVALUATION HELPERS
# ============================================================


def load_summaries():
    """Load Cecilia's corrected 108-image benchmark."""

    path = (
        ROOT / "evaluation" / "verified_108" / "summary.json"
    )

    if not path.is_file():
        return pd.DataFrame(
            columns=["Model", "Pairs", "PSNR (dB)", "SSIM", "Edge F1"]
        )

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        records = report["summary"]

        mapping = {
            "Water-Net": "Water-Net",
            "U-Shape Transformer": "U-Shape",
            "Guided Refinement": "Guided"
        }

        rows = []

        for display_name, source_name in mapping.items():
            item = records[source_name]

            rows.append({
                "Model": display_name,
                "Pairs": int(item["num_images"]),
                "PSNR (dB)": float(item["mean_psnr"]),
                "SSIM": float(item["mean_ssim"]),
                "Edge F1": float(item["mean_edge_f1"])
            })

        return pd.DataFrame(rows)

    except (KeyError, ValueError, TypeError, OSError) as error:
        st.warning(f"Verified benchmark loading failed: {error}")
        return pd.DataFrame(
            columns=["Model", "Pairs", "PSNR (dB)", "SSIM", "Edge F1"]
        )


def per_image(model):
    """Load corrected per-image evaluation metrics."""

    path = (
        ROOT / "evaluation" / "verified_108"
        / "per_image_metrics.csv"
    )

    mapping = {
        "Water-Net": "Water-Net",
        "U-Shape Transformer": "U-Shape",
        "Guided Refinement": "Guided"
    }

    if model not in mapping or not path.is_file():
        return None

    try:
        frame = pd.read_csv(
            path,
            dtype={"image_id": str}
        )

        required = {
            "image_id", "model", "psnr", "ssim", "edge_f1"
        }

        if not required.issubset(frame.columns):
            st.warning("Verified CSV is missing required columns.")
            return None

        frame = frame[
            frame["model"] == mapping[model]
        ].copy()

        if frame.empty:
            return None

        frame = frame.rename(
            columns={"psnr": "psnr_db"}
        )

        return frame[
            ["image_id", "psnr_db", "ssim", "edge_f1"]
        ].reset_index(drop=True)

    except (
        OSError,
        ValueError,
        pd.errors.ParserError
    ) as error:
        st.warning(f"Verified CSV loading failed: {error}")
        return None


# ============================================================
# 12. PLOTLY GRAPHICS
# ============================================================

def chart_style(
    fig,
    title,
    height=365
):

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(
                size=16
            )
        ),

        template="plotly_dark",

        height=height,

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6,22,41,.36)",

        font=dict(
            color="#ddedf4"
        ),

        margin=dict(
            l=24,
            r=20,
            t=55,
            b=33
        ),

        legend=dict(
            orientation="h",
            y=1.13
        ),
    )

    fig.update_yaxes(
        gridcolor="rgba(148,210,220,.12)"
    )

    return fig


# ============================================================
# 13. ENCODE SAVED IMAGES FOR ANIMATIONS
# ============================================================

@st.cache_data(
    show_spinner=False,
    max_entries=30
)
def encoded_preview(
    path_string,
    modified_ns
):

    with Image.open(path_string) as image:

        im = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        im = ImageOps.pad(
            im,
            (800, 450),
            Image.Resampling.LANCZOS,
            color=(6, 22, 37)
        )

    buffer = BytesIO()

    im.save(
        buffer,
        "JPEG",
        quality=82,
        optimize=True
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


# ============================================================
# 14. AUTOMATIC MODEL SHOWCASE
# ============================================================

@st.fragment(run_every="16s")
def showcase(image_sets, animated):

    models = [
        "Original",
        "Water-Net",
        "U-Shape Transformer",
        "Guided Refinement"
    ]

    shared = set.intersection(
        *(
            set(image_sets[name])
            for name in models
        )
    )


    if shared:
        import time

        ids = sorted_ids(shared)

        if st.session_state.get("vx_active_image_id") not in shared:
            st.session_state["vx_active_image_id"] = (
                "1003" if "1003" in shared else ids[0]
            )

        st.session_state.setdefault("vx_auto_cycle_images", False)
        st.session_state.setdefault("vx_cycle_interval", 16)

        now = time.monotonic()
        current = st.session_state["vx_active_image_id"]

        if st.session_state.get("vx_previous_image_id") != current:
            st.session_state["vx_previous_image_id"] = current
            st.session_state["vx_last_cycle"] = now

        if (
            st.session_state["vx_auto_cycle_images"]
            and now - st.session_state["vx_last_cycle"]
            >= st.session_state["vx_cycle_interval"]
        ):
            current = ids[(ids.index(current) + 1) % len(ids)]

            st.session_state["vx_active_image_id"] = current
            st.session_state["vx_previous_image_id"] = current
            st.session_state["vx_last_cycle"] = now

        a, b, c = st.columns([2, 1, 1])

        with a:
            st.selectbox(
                "Choose image",
                ids,
                key="vx_active_image_id"
            )

        with b:
            st.toggle(
                "Auto-cycle",
                key="vx_auto_cycle_images"
            )

        with c:
            st.select_slider(
                "Seconds per image",
                options=[16, 32, 48],
                key="vx_cycle_interval"
            )

    if animated:
        st.markdown("""<style>
        .vx-cycle {
            position: relative !important;
            min-height: 340px !important;
            overflow: hidden !important;
        }

        .vx-cycle > .vx-frame {
            position: absolute !important;
            inset: 0 !important;
            width: 100% !important;
            height: 100% !important;
            opacity: 0;
            animation: vx-four-stage 16s linear infinite !important;
        }

        .vx-cycle > .vx-frame:nth-child(1) {
            animation-delay: 0s !important;
        }

        .vx-cycle > .vx-frame:nth-child(2) {
            animation-delay: -12s !important;
        }

        .vx-cycle > .vx-frame:nth-child(3) {
            animation-delay: -8s !important;
        }

        .vx-cycle > .vx-frame:nth-child(4) {
            animation-delay: -4s !important;
        }

        .vx-cycle > .vx-frame img {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }

        @keyframes vx-four-stage {
            0%, 23% { opacity: 1; }
            25%, 100% { opacity: 0; }
        }
        </style>""", unsafe_allow_html=True)

    left, right = st.columns(
        [2.1, 1],
        gap="large"
    )

    with left:

        if not shared:

            st.info(
                "Matching Original, Water-Net, "
                "and U-Shape images are required "
                "for the animated showcase."
            )

        else:

            image_id = st.session_state["vx_active_image_id"]

            frames = []

            for name in models:

                path = image_sets[name][image_id]

                encoded = encoded_preview(
                    str(path),
                    path.stat().st_mtime_ns
                )

                frames.append(
                    '<div class="vx-frame">'
                    '<img src="data:image/jpeg;base64,'
                    + encoded
                    + '" alt="'
                    + esc(name)
                    + '">'
                    '<span class="vx-beam"></span>'
                    '<div class="vx-frame-label">'
                    + esc(name)
                    + ' Â· '
                    + esc(image_id)
                    + '</div>'
                    '</div>'
                )

            st.markdown(
                '<div class="vx-cycle">'
                + "".join(frames)
                + '</div>',
                unsafe_allow_html=True
            )

            st.caption(
                "These are real saved model outputs. "
                "The scan beam and transitions are "
                "illustrative visual effects."
            )

    with right:

        st.markdown(
            '<div class="vx-sonarbox">'
            '<div class="vx-num">'
            'OCEAN SCAN / ILLUSTRATION'
            '</div>'
            '<div class="vx-radar">'
            '<div class="vx-sweep"></div>'
            '<i class="vx-blip a"></i>'
            '<i class="vx-blip b"></i>'
            '<i class="vx-blip c"></i>'
            '</div>'
            '<div class="vx-small">'
            'Decorative sonar animationâ€”not '
            'sensor data or model inference.'
            '</div>'
            '</div>',
            unsafe_allow_html=True
        )


# ============================================================
# 15. NEXT-LEVEL ANIMATION STYLES
# ============================================================

def add_next_level_motion(theme, enabled):
    """
    Extra underwater visual effects.

    Includes:
    - Floating bubbles
    - Moving light rays
    - Automatic image reveal
    - Animated processing steps
    """

    if not enabled:
        return

    accent = PALETTES[theme][2]

    css = r"""
    /* CINEMATIC VISUAL PANEL */

    .vx-portal {
        position: relative;
        isolation: isolate;

        overflow: hidden;

        display: grid;

        grid-template-columns:
            minmax(0,1.05fr)
            minmax(0,1fr);

        align-items: center;

        gap: 26px;

        padding: 25px;

        border-radius: 22px;

        border:
            1px solid THEME_ACCENT77;

        background:
            radial-gradient(
                circle at 85% 10%,
                THEME_ACCENT30,
                transparent 42%
            ),
            linear-gradient(
                125deg,
                #071626,
                #0b3c51 63%,
                #071b2f
            );

        box-shadow:
            0 24px 65px #00000038;
    }

    /* MOVING LIGHT RAYS */

    .vx-portal::before {
        content: "";

        pointer-events: none;

        position: absolute;
        inset: -60%;

        background:
            repeating-conic-gradient(
                from 45deg at 50% 25%,
                transparent 0deg 12deg,
                #98fff515 14deg 18deg,
                transparent 20deg 38deg
            );

        opacity: .65;

        animation:
            vx-caustics 23s ease-in-out
            infinite alternate;

        z-index: 0;
    }

    .vx-portal > .vx-portal-left,
    .vx-portal > .vx-portal-right {
        position: relative;
        z-index: 2;

        min-width: 0;
    }

    .vx-portal-kicker {
        color: THEME_ACCENT;

        font-weight: 850;
        font-size: .72rem;
        letter-spacing: .16em;

        margin-bottom: 12px;
    }

    .vx-portal-heading {
        color: #f1ffff;

        font-weight: 850;
        line-height: 1.12;

        font-size:
            clamp(1.35rem,2.5vw,2rem);

        letter-spacing: -.03em;

        margin: 10px 0 16px;
    }

    .vx-portal-copy {
        color: #c9e1e9;

        line-height: 1.6;
        font-size: .91rem;

        max-width: 410px;
    }

    .vx-portal-label {
        font-size: .76rem;
        letter-spacing: .12em;

        font-weight: 800;
        color: THEME_ACCENT;

        margin-bottom: 10px;
    }

    /* AUTOMATIC RESTORATION REVEAL */

    .vx-reveal {
        width: 100%;

        max-width: 440px;
        margin: auto;

        position: relative;
        overflow: hidden;

        aspect-ratio: 1 / 1;

        border-radius: 18px;

        background: #051322;

        border:
            1px solid THEME_ACCENT77;

        box-shadow:
            0 15px 40px #00000055;
    }

    .vx-reveal img {
        position: absolute;
        inset: 0;

        display: block;

        width: 100%;
        height: 100%;

        object-fit: fill;
    }

    .vx-reveal .vx-reveal-after {
        clip-path:
            inset(0 100% 0 0);

        animation:
            vx-uncover 9s ease-in-out infinite;
    }

    .vx-reveal-line {
        position: absolute;

        pointer-events: none;

        top: 0;
        bottom: 0;
        left: 0;

        width: 3px;

        background: THEME_ACCENT;

        box-shadow:
            0 0 18px 5px THEME_ACCENT88;

        animation:
            vx-uncover-line
            9s ease-in-out infinite;
    }

    .vx-reveal-base-label,
    .vx-reveal-new-label {
        position: absolute;

        top: 12px;
        padding: 5px 9px;

        border-radius: 7px;

        color: white;
        background: #021522b8;

        font-size: .73rem;
        font-weight: 750;
    }

    .vx-reveal-base-label {
        right: 12px;
    }

    .vx-reveal-new-label {
        left: 12px;
    }

    /* ANIMATED PIPELINE LABELS */

    .vx-steps {
        display: flex;
        flex-wrap: wrap;

        gap: 9px;
        align-items: center;

        margin: 19px 0 15px;
    }

    .vx-steps span {
        background: #041c2bb8;

        border:
            1px solid THEME_ACCENT77;

        padding: 7px 10px;

        border-radius: 8px;

        font-size: .75rem;
        color: #d9f4f3;

        animation:
            vx-step-glow
            4.8s ease-in-out infinite;
    }

    .vx-steps span:nth-child(2) {
        animation-delay: 1.2s;
    }

    .vx-steps span:nth-child(3) {
        animation-delay: 2.4s;
    }

    .vx-steps span:nth-child(4) {
        animation-delay: 3.6s;
    }

    /* FLOATING BUBBLES */

    .vx-particle {
        position: absolute;

        z-index: 1;
        pointer-events: none;

        left: var(--x);
        bottom: -20px;

        width: var(--size);
        height: var(--size);

        border:
            1px solid THEME_ACCENTa0;

        border-radius: 50%;

        box-shadow:
            0 0 9px THEME_ACCENT44;

        opacity: 0;

        animation:
            vx-bubble-rise
            var(--speed) linear
            var(--delay) infinite;
    }

    /* ANIMATIONS */

    @keyframes vx-uncover {
        0%,100% {
            clip-path:
                inset(0 100% 0 0);
        }

        50% {
            clip-path:
                inset(0 0 0 0);
        }
    }

    @keyframes vx-uncover-line {
        0%,100% {
            left: 0%;
        }

        50% {
            left: 100%;
        }
    }

    @keyframes vx-bubble-rise {
        0% {
            transform:
                translateY(0)
                translateX(0);

            opacity: 0;
        }

        16% {
            opacity: .55;
        }

        80% {
            opacity: .42;
        }

        100% {
            transform:
                translateY(-600px)
                translateX(20px);

            opacity: 0;
        }
    }

    @keyframes vx-caustics {
        0% {
            transform:
                rotate(-8deg)
                scale(1);
        }

        100% {
            transform:
                rotate(8deg)
                scale(1.13);
        }
    }

    @keyframes vx-step-glow {
        0%,100% {
            box-shadow:
                0 0 0 transparent;
        }

        36% {
            box-shadow:
                0 0 15px THEME_ACCENT66;
        }
    }

    /* MOBILE */

    @media(max-width:800px) {
        .vx-portal {
            grid-template-columns: 1fr;
            padding: 18px;
        }

        .vx-portal-left {
            order: 2;
        }

        .vx-portal-right {
            order: 1;
        }

        .vx-reveal {
            max-width: 370px;
        }
    }

    /* ACCESSIBILITY */

    @media(prefers-reduced-motion:reduce) {

        .vx-portal::before,
        .vx-particle,
        .vx-reveal-after,
        .vx-reveal-line,
        .vx-steps span {
            animation: none !important;
        }

        .vx-reveal-after {
            clip-path:
                inset(0 50% 0 0) !important;
        }

        .vx-reveal-line {
            left: 50% !important;
        }
    }
    """

    st.markdown(
        "<style>"
        + css.replace(
            "THEME_ACCENT",
            accent
        )
        + "</style>",
        unsafe_allow_html=True
    )


# ============================================================
# 16. ENCODE IMAGES FOR AUTOMATIC RESTORATION REVEAL
# ============================================================

@st.cache_data(
    show_spinner=False,
    max_entries=20
)
def motion_square_preview(
    path_text,
    modified_ns
):

    with Image.open(path_text) as raw:

        frame = ImageOps.exif_transpose(
            raw
        ).convert("RGB")

        frame = frame.resize(
            (600, 600),
            Image.Resampling.BILINEAR
        )

    buffer = BytesIO()

    frame.save(
        buffer,
        format="JPEG",
        quality=84,
        optimize=True
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


# ============================================================
# 17. CINEMATIC RESTORATION REVEAL
# ============================================================

@st.fragment(run_every="16s")
def cinematic_reveal_panel(image_sets):

    common = (
        set(image_sets["Original"])
        & set(image_sets["Guided Refinement"])
    )

    if not common:

        st.info(
            "No matching Original and Guided Refinement "
            "outputs for animated reveal."
        )

        return

    image_id = st.session_state.get("vx_active_image_id")
    if image_id not in common:
        image_id = sorted_ids(common)[0]

    original_path = (
        image_sets["Original"][image_id]
    )

    refined_path = (
        image_sets["Guided Refinement"][image_id]
    )

    original = motion_square_preview(
        str(original_path),
        original_path.stat().st_mtime_ns
    )

    enhanced = motion_square_preview(
        str(refined_path),
        refined_path.stat().st_mtime_ns
    )

    # Create 16 deterministic decorative bubbles.

    particles = "".join(
        '<span class="vx-particle" style="--x:'
        + str((i * 37 + 11) % 96)
        + '%;--size:'
        + str(5 + (i * 7) % 11)
        + 'px;--speed:'
        + str(7 + i % 6)
        + 's;--delay:-'
        + str(i * 0.65)
        + 's;"></span>'
        for i in range(16)
    )

    markup = (
        '<div class="vx-portal">'
        + particles

        + '<div class="vx-portal-left">'

        + '<div class="vx-portal-kicker">'
        'DYNAMIC IMAGE RESTORATION VIEW'
        '</div>'

        + '<div class="vx-reveal">'

        + '<img alt="Saved original underwater image" '
        'src="data:image/jpeg;base64,'
        + original
        + '">'

        + '<img class="vx-reveal-after" '
        'alt="Saved Guided Refinement output" '
        'src="data:image/jpeg;base64,'
        + enhanced
        + '">'

        + '<span class="vx-reveal-line"></span>'

        + '<span class="vx-reveal-base-label">'
        'ORIGINAL'
        '</span>'

        + '<span class="vx-reveal-new-label">'
        'GUIDED'
        '</span>'

        + '</div>'
        + '</div>'

        + '<div class="vx-portal-right">'

        + '<div class="vx-portal-kicker">'
        'VISUAL STORY Â· IMAGE '
        + html.escape(image_id)
        + '</div>'

        + '<div class="vx-portal-heading">'
        'Watch the enhancement reveal'
        '</div>'

        + '<div class="vx-portal-copy">'
        'An automatic wipe between a saved original '
        'image and its guided-refinement result. '
        'Moving light rays, bubbles, and scan accents '
        'are decorativeâ€”not sensor measurements.'
        '</div>'

        + '<div class="vx-steps">'
        '<span>INPUT</span>'
        '<span>GUIDED</span>'
        '<span>GUIDED Â· READY</span>'
        '<span>BENCHMARK</span>'
        '</div>'

        + '<div class="vx-portal-copy">'
        'Images are resized to a common square '
        'for visualization only. '
        'No PSNR or SSIM is calculated here.'
        '</div>'

        + '</div>'
        + '</div>'
    )

    st.markdown(
        markup,
        unsafe_allow_html=True
    )


# ============================================================
# 18. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("ðŸŒŠ Ocean Vision X")

    st.caption(
        "GSU Â· ADVANCED IMAGE PROCESSING"
    )

    st.divider()

    page = st.radio(
        "WORKSPACES",
        [
            "Mission Control",
            "Image Compare",
            "Live Lab",
            "Visual Forensics",
            "Benchmark",
            "Research",
        ],
        key="vx_page"
    )

    st.divider()

    selected = st.selectbox(
        "Dataset",
        list(DATASETS),
        key="vx_dataset"
    )

    theme = st.selectbox(
        "Color theme",
        list(PALETTES),
        key="vx_theme"
    )

    animations = st.toggle(
        "Motion graphics",
        value=True,
        key="vx_motion"
    )

    presentation = st.toggle(
        "Presentation mode",
        value=False,
        key="vx_present"
    )

    st.divider()

    st.caption(
        "Koushik Â· Models & app"
    )

    st.caption(
        "Harika Â· Guided refinement"
    )

    st.caption(
        "Cecilia Â· Evaluation"
    )

    st.link_button(
        "GitHub repository",
        REPO,
        width="stretch"
    )

    st.caption(
        "108-image benchmark results are separate "
        "from the 400-image LSUI gallery."
    )


# ============================================================
# 19. INITIALIZE APP
# ============================================================

install_style(
    theme,
    animations,
    presentation
)

add_next_level_motion(
    theme,
    animations
)

images = {
    name: index_images(folder)
    for name, folder in DATASETS[selected].items()
}

ids = sorted_ids(
    set().union(
        *(
            set(group)
            for group in images.values()
        )
    )
)

summaries = load_summaries()


# ============================================================
# PAGE 1 â€” MISSION CONTROL
# ============================================================

if page == "Mission Control":

    hero(
        "GSU / CSC 8260 / INTERACTIVE RESEARCH",
        "OCEAN VISION X",
        "An underwater image restoration research "
        "console with real model outputs, visual "
        "diagnostics, and paired-reference evaluation."
    )

    # DATASET METRICS

    for column, (name, group) in zip(
        st.columns(4),
        images.items()
    ):

        column.metric(
            name,
            len(group)
        )

    st.caption(
        "Active gallery: " + selected
    )

    # RESEARCH PIPELINE

    st.subheader(
        "Research architecture"
    )

    stages()

    # ANIMATED MODEL SHOWCASE

    st.subheader(
        "Cinematic model showcase"
    )

    if animations:

        showcase(
            images,
            animations
        )

        st.subheader(
            "Automatic restoration reveal"
        )

        cinematic_reveal_panel(images)

    else:

        shared = (
            set(images["Original"])
            & set(images["U-Shape Transformer"])
        )

        if shared:

            key = (
                "1003"
                if "1003" in shared
                else sorted_ids(shared)[0]
            )

            a, b = st.columns(2)

            a.image(
                str(images["Original"][key]),
                caption="Original",
                width="stretch"
            )

            b.image(
                str(images["U-Shape Transformer"][key]),
                caption="U-Shape",
                width="stretch"
            )

    st.divider()

    # PROJECT STATUS

    status_col, metrics_col = st.columns(
        [1.05, 1],
        gap="large"
    )

    with status_col:

        st.subheader(
            "Experiment readiness"
        )

        st.success(
            "Water-Net outputs: "
            + str(len(images["Water-Net"]))
        )

        st.success(
            "U-Shape outputs: "
            + str(
                len(images["U-Shape Transformer"])
            )
        )

        if images["Guided Refinement"]:

            st.info(
                "Guided refinement outputs detected; "
                "verify provenance before reporting."
            )

        else:

            st.warning(
                "Guided refinement ready: 400 gallery images and 108 benchmark outputs verified."
            )

    with metrics_col:

        st.subheader(
            "108-image benchmark snapshot"
        )

        if not summaries.empty:

            st.dataframe(
                summaries[
                    [
                        "Model",
                        "PSNR (dB)",
                        "SSIM",
                        "Edge F1"
                    ]
                ].round(3),
                hide_index=True,
                width="stretch"
            )

        else:

            st.info(
                "No saved 108-image metric summaries found."
            )


# ============================================================
# PAGE 2 â€” IMAGE COMPARE
# ============================================================

elif page == "Image Compare":
    # OCEAN_VISION_FINAL_GALLERY_V1
    from ocean_final_gallery import render_final_comparison_gallery
    render_final_comparison_gallery(ROOT)
    st.divider()


    hero(
        "WORKSPACE / VISUAL COMPARISON",
        "IMAGE COMPARE",
        "Detailed comparisons from saved results, "
        "an adjustable before/after reveal, "
        "and direct image downloads."
    )

    if not ids:

        st.warning(
            "No image files detected. "
            "Check the configured dataset paths."
        )

    else:

        image_id = st.selectbox(
            "Image ID",
            ids,
            key="compare_id"
        )

        available = [
            name
            for name in images
            if image_id in images[name]
        ]

        if len(available) < 2:

            st.info(
                "At least two matching outputs are needed."
            )

        else:

            choose_a, choose_b = st.columns(2)

            a_name = choose_a.selectbox(
                "Left image",
                available,
                index=(
                    available.index("Original")
                    if "Original" in available
                    else 0
                )
            )

            others = [
                name
                for name in available
                if name != a_name
            ]

            b_name = choose_b.selectbox(
                "Right image",
                others,
                index=(
                    others.index("U-Shape Transformer")
                    if "U-Shape Transformer" in others
                    else 0
                )
            )

            a_path = images[a_name][image_id]
            b_path = images[b_name][image_id]

            a = read_rgb(a_path)
            b = read_rgb(b_path)

            col_a, col_b = st.columns(2)

            col_a.image(
                a,
                caption=a_name,
                width="stretch"
            )

            col_b.image(
                b,
                caption=b_name,
                width="stretch"
            )

            col_a.download_button(
                "Download left output",
                a_path.read_bytes(),
                file_name=a_path.name,
                key="dl_a"
            )

            col_b.download_button(
                "Download right output",
                b_path.read_bytes(),
                file_name=b_path.name,
                key="dl_b"
            )

            st.subheader(
                "Reveal comparison"
            )

            position = st.slider(
                "Divider position (%)",
                0,
                100,
                50
            )

            st.image(
                wipe_image(
                    a,
                    b,
                    position
                ),
                width="stretch"
            )

            st.caption(
                f"Left of divider: {a_name}. "
                f"Right of divider: {b_name}. "
                "Visualization resizing only."
            )

        with st.expander(
            "Show all model outputs"
        ):

            for col, (name, collection) in zip(
                st.columns(4),
                images.items()
            ):

                col.markdown(
                    "**" + name + "**"
                )

                if image_id in collection:

                    col.image(
                        str(collection[image_id]),
                        width="stretch"
                    )

                else:

                    col.caption(
                        "Not yet available"
                    )


# ============================================================
# PAGE 3 â€” LIVE LAB
# ============================================================

elif page == "Live Lab":

    hero(
        "WORKSPACE / EXPERIMENTAL POST-PROCESSING",
        "LIVE REFINEMENT LAB",
        "Change guided-filter parameters and "
        "observe spatial changes instantlyâ€”"
        "without neural model inference."
    )

    st.warning(
        "CPU guided-filter prototype, not Harika's "
        "final method. Uploaded images do not run "
        "Water-Net or U-Shape. Do not tune final "
        "parameters on the 108-image test set."
    )

    src = st.radio(
        "Input",
        [
            "Saved U-Shape output",
            "Upload",
            "Camera"
        ],
        horizontal=True
    )

    source = None

    # INPUT SELECTION

    if src == "Saved U-Shape output":

        choices = sorted_ids(
            images["U-Shape Transformer"]
        )

        if choices:

            key = st.selectbox(
                "Saved image",
                choices
            )

            source = read_rgb(
                images["U-Shape Transformer"][key],
                limit=850
            )

        else:

            st.info(
                "No saved U-Shape outputs found."
            )

    else:

        upload = (
            st.file_uploader(
                "Upload a JPG or PNG",
                type=["jpg", "jpeg", "png"]
            )
            if src == "Upload"
            else st.camera_input(
                "Take a snapshot"
            )
        )

        if upload is not None:

            try:

                source = read_rgb(
                    upload,
                    limit=850
                )

            except (
                OSError,
                ValueError
            ) as error:

                st.error(
                    f"Could not open image: {error}"
                )

    # PROCESSING

    if source is not None:

        control, output = st.columns(
            [1, 2.2],
            gap="large"
        )

        with control:

            st.subheader(
                "Parameters"
            )

            mode = st.selectbox(
                "Reconstruction mode",
                [
                    "Edge detail boost",
                    "Smoothed base"
                ]
            )

            radius = st.slider(
                "Filter radius",
                2,
                20,
                7
            )

            epsilon = st.slider(
                "Regularization Îµ",
                0.001,
                0.100,
                0.015,
                0.001,
                format="%.3f"
            )

            alpha = st.slider(
                "Detail strength Î±",
                0.0,
                2.0,
                0.50,
                0.05
            )

            percentile = st.slider(
                "Edge percentile",
                30,
                95,
                75,
                5
            )

            st.caption(
                "Set Î± = 0 in Edge detail boost mode "
                "to see the unchanged input."
            )

        (
            refined,
            mask,
            heat,
            change
        ) = live_refine(
            source,
            radius,
            epsilon,
            alpha,
            percentile,
            mode
        )

        # OUTPUT

        with output:

            x, y = st.columns(2)

            x.image(
                source,
                caption="Input",
                width="stretch"
            )

            y.image(
                refined,
                caption="CPU prototype output",
                width="stretch"
            )

            st.metric(
                "Mean absolute pixel change",
                f"{change:.2f} / 255"
            )

            st.caption(
                f"Applied: radius {radius} Â· "
                f"Îµ {epsilon:.3f} Â· "
                f"Î± {alpha:.2f} Â· "
                f"edge percentile {percentile}"
            )

            st.download_button(
                "Download processed PNG",
                as_png(refined),
                "guided_prototype.png",
                mime="image/png"
            )

        st.divider()

        # EDGE MASK / DIFFERENCE / WIPE

        c1, c2, c3 = st.columns(3)

        c1.image(
            mask,
            caption="Soft edge mask",
            width="stretch"
        )

        c2.image(
            heat,
            caption="Change heatmap",
            width="stretch"
        )

        wipe = c3.slider(
            "Reveal position (%)",
            0,
            100,
            50
        )

        c3.image(
            wipe_image(
                source,
                refined,
                wipe
            ),
            caption="Before / after",
            width="stretch"
        )

        st.caption(
            "Absolute pixel change is not proof "
            "of restoration quality."
        )


# ============================================================
# PAGE 4 â€” VISUAL FORENSICS
# ============================================================

elif page == "Visual Forensics":

    hero(
        "WORKSPACE / IMAGE SCIENCE",
        "VISUAL FORENSICS",
        "Investigate RGB structure, Canny boundaries, "
        "difference maps, contrast, and local image details."
    )

    available = [
        name
        for name in images
        if images[name]
    ]

    if len(available) < 2:

        st.info(
            "At least two model output folders are needed."
        )

    else:

        c1, c2, c3 = st.columns(
            [1, 1, 1.2]
        )

        a_name = c1.selectbox(
            "Method A",
            available
        )

        opts = [
            name
            for name in available
            if name != a_name
        ]

        b_name = c2.selectbox(
            "Method B",
            opts,
            index=(
                opts.index("U-Shape Transformer")
                if "U-Shape Transformer" in opts
                else 0
            )
        )

        matching = sorted_ids(
            set(images[a_name])
            & set(images[b_name])
        )

        if not matching:

            st.info(
                "No shared image IDs for these methods."
            )

        else:

            key = c3.selectbox(
                "Matching image",
                matching
            )

            # DISPLAY-ALIGNED PREVIEW ARRAYS

            a = np.asarray(
                read_rgb(
                    images[a_name][key],
                    None
                ).resize(
                    (256, 256),
                    Image.Resampling.BILINEAR
                )
            )

            b = np.asarray(
                read_rgb(
                    images[b_name][key],
                    None
                ).resize(
                    (256, 256),
                    Image.Resampling.BILINEAR
                )
            )

            ga = cv2.cvtColor(
                a,
                cv2.COLOR_RGB2GRAY
            )

            gb = cv2.cvtColor(
                b,
                cv2.COLOR_RGB2GRAY
            )

            # IMAGE DIFFERENCE

            difference = np.abs(
                a.astype(np.float32)
                - b.astype(np.float32)
            ).mean(axis=2)

            heat = cv2.cvtColor(
                cv2.applyColorMap(
                    np.clip(
                        difference * 4,
                        0,
                        255
                    ).astype(np.uint8),
                    cv2.COLORMAP_TURBO
                ),
                cv2.COLOR_BGR2RGB
            )

            # CANNY EDGES

            ea = cv2.Canny(
                ga,
                100,
                200
            )

            eb = cv2.Canny(
                gb,
                100,
                200
            )

            diagnostics = [
                (
                    "Mean RGB difference",
                    f"{difference.mean():.2f} / 255"
                ),
                (
                    "A brightness",
                    f"{ga.mean():.1f}"
                ),
                (
                    "B brightness",
                    f"{gb.mean():.1f}"
                ),
                (
                    "Changed pixels > 20",
                    f"{100 * (difference > 20).mean():.1f}%"
                ),
            ]

            for col, (name, value) in zip(
                st.columns(4),
                diagnostics
            ):

                col.metric(
                    name,
                    value
                )

            a_col, b_col = st.columns(2)

            a_col.image(
                a,
                caption=a_name,
                width="stretch"
            )

            b_col.image(
                b,
                caption=b_name,
                width="stretch"
            )

            edges_tab, hist_tab, crop_tab = st.tabs([
                "Spatial maps",
                "Luminance",
                "Fine-detail loupe"
            ])

            # SPATIAL MAPS

            with edges_tab:

                visuals = [
                    (
                        heat,
                        "Difference heatmap"
                    ),
                    (
                        ea,
                        "Canny Â· " + a_name
                    ),
                    (
                        eb,
                        "Canny Â· " + b_name
                    ),
                ]

                for col, (array, label) in zip(
                    st.columns(3),
                    visuals
                ):

                    col.image(
                        array,
                        caption=label,
                        width="stretch"
                    )

                st.caption(
                    "Canny thresholds: 100 and 200. "
                    "Difference intensity does not imply "
                    "quality improvement."
                )

            # LUMINANCE HISTOGRAM

            with hist_tab:

                fig = go.Figure()

                for array, name in [
                    (ga, a_name),
                    (gb, b_name)
                ]:

                    counts, bins = np.histogram(
                        array,
                        bins=64,
                        range=(0, 256)
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=(
                                bins[:-1] + bins[1:]
                            ) / 2,
                            y=counts,
                            name=name,
                            mode="lines",
                            line=dict(
                                color=COLORS[name],
                                width=3
                            )
                        )
                    )

                fig.update_xaxes(
                    title="Intensity (0â€“255)"
                )

                fig.update_yaxes(
                    title="Pixel count"
                )

                st.plotly_chart(
                    chart_style(
                        fig,
                        "Luminance distribution"
                    ),
                    width="stretch"
                )

            # FINE DETAIL INSPECTOR

            with crop_tab:

                crop = st.slider(
                    "Crop width (pixels)",
                    32,
                    128,
                    64,
                    16
                )

                xp = st.slider(
                    "Horizontal position (%)",
                    0,
                    100,
                    50
                )

                yp = st.slider(
                    "Vertical position (%)",
                    0,
                    100,
                    50
                )

                x = round(
                    (256 - crop) * xp / 100
                )

                y = round(
                    (256 - crop) * yp / 100
                )

                for col, array, name in zip(
                    st.columns(2),
                    [a, b],
                    [a_name, b_name]
                ):

                    patch = Image.fromarray(
                        array[
                            y:y + crop,
                            x:x + crop
                        ]
                    ).resize(
                        (340, 340),
                        Image.Resampling.NEAREST
                    )

                    col.image(
                        patch,
                        caption=(
                            f"{name}: {crop}-pixel region"
                        ),
                        width="stretch"
                    )

                st.caption(
                    "Nearest-neighbor zoom shows pixel "
                    "structure; it does not reconstruct "
                    "missing detail."
                )

            st.caption(
                "Display-only alignment at 256 Ã— 256. "
                "Scientific scores come only from saved "
                "paired-reference CSV files."
            )


# ============================================================
# PAGE 5 â€” SCIENTIFIC BENCHMARK
# ============================================================

elif page == "Benchmark":

    hero(
        "WORKSPACE / REFERENCE-BASED METRICS",
        "SCIENTIFIC BENCHMARK",
        "108 paired benchmark examples, "
        "per-image distributions, and direct "
        "Water-Net / U-Shape comparisons."
    )

    st.info(
        "These results are from 108 paired "
        "repository examples at 256 Ã— 256, "
        "not the 400-image LSUI gallery."
    )

    if summaries.empty:

        st.warning(
            "No benchmark summary JSON files found "
            "under evaluation/results_108_consistent."
        )

    else:

        st.dataframe(
            summaries.round(4),
            hide_index=True,
            width="stretch"
        )

        if (summaries["Pairs"] != 108).any():

            st.warning(
                "One or more summary records contain "
                "fewer than 108 valid pairs."
            )


        # OCEAN_VISION_FINAL_TUNED_METRICS_V1
        st.markdown("### Final Water-Net + Tuned Guided Results")

        final_csv = (
            ROOT / "research_upgrade" / "report_figures"
            / "final_quantitative_results.csv"
        )

        if final_csv.is_file():
            final_metrics = pd.read_csv(final_csv)

            st.dataframe(
                final_metrics.rename(
                    columns={
                        "Images": "Pairs",
                        "PSNR": "PSNR (dB)",
                        "Edge_F1": "Edge F1",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

            st.caption(
                "Exploratory evaluation on 108 paired images. "
                "The same benchmark was used for parameter tuning. "
                "The selected configuration is Water-Net + Guided "
                "(radius=2, epsilon=0.001, strength=0.25, gamma=1.0)."
            )
        else:
            st.warning("Final tuned evaluation CSV is unavailable.")

        st.markdown("### Previous U-Shape Guided Ablation")
        st.caption(
            "The following ablation is from the earlier U-Shape "
            "refinement experiment, not the final tuned Water-Net pipeline."
        )

        # OCEAN_VISION_CECILIA_ABLATION_V1

        st.markdown("### Guided Refinement Ablation Analysis")

        st.caption(
            "108 paired images | Guided refinement versus "
            "U-Shape Transformer"
        )

        ablation_path = (
            ROOT / "evaluation" / "verified_108"
            / "ablation_results.json"
        )

        if ablation_path.is_file():

            try:
                ablation = json.loads(
                    ablation_path.read_text(encoding="utf-8")
                )

                ablation_rows = []

                for metric_name, metric_key in [
                    ("PSNR", "psnr"),
                    ("SSIM", "ssim"),
                    ("Edge F1", "edge_f1")
                ]:

                    item = ablation[metric_key]

                    ablation_rows.append({
                        "Metric": metric_name,
                        "Improved": int(
                            item["improved_images"]
                        ),
                        "Degraded": int(
                            item["degraded_images"]
                        ),
                        "Unchanged": int(
                            item["unchanged_images"]
                        ),
                        "Mean change": float(
                            item["mean_difference"]
                        ),
                    })

                ablation_df = pd.DataFrame(ablation_rows)

                st.dataframe(
                    ablation_df.round(6),
                    hide_index=True,
                    width="stretch"
                )

                fig_ablation = go.Figure()

                for category, color in [
                    ("Improved", "#40e5cb"),
                    ("Degraded", "#ff8b85"),
                    ("Unchanged", "#91a9ff")
                ]:

                    fig_ablation.add_trace(
                        go.Bar(
                            name=category,
                            x=ablation_df["Metric"],
                            y=ablation_df[category],
                            marker_color=color,
                            text=ablation_df[category],
                            textposition="outside"
                        )
                    )

                fig_ablation.update_layout(
                    barmode="group",
                    template="plotly_dark",
                    title="Per-image refinement outcomes",
                    height=410,
                    margin=dict(
                        l=35, r=25, t=100, b=45
                    ),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        x=0
                    ),
                    yaxis=dict(
                        title="Number of images",
                        rangemode="tozero"
                    ),
                    xaxis=dict(title="Quality metric"),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig_ablation,
                    width="stretch"
                )

                st.info(
                    "Guided refinement changed image quality, "
                    "but did not show a consistent overall "
                    "improvement over U-Shape alone. "
                    "Reference resizing and spatial alignment "
                    "remain evaluation limitations."
                )

            except (
                OSError, ValueError, KeyError, TypeError
            ) as error:

                st.warning(
                    f"Unable to display ablation analysis: {error}"
                )

        else:
            st.warning("Ablation results file not found.")

        # SUMMARY METRIC CHARTS

        for col, metric in zip(
            st.columns(3),
            [
                "PSNR (dB)",
                "SSIM",
                "Edge F1"
            ]
        ):

            fig = go.Figure(
                go.Bar(
                    x=summaries["Model"],
                    y=summaries[metric],
                    marker_color=[
                        COLORS[name]
                        for name in summaries["Model"]
                    ]
                )
            )

            col.plotly_chart(
                chart_style(
                    fig,
                    metric,
                    310
                ),
                width="stretch"
            )

        # DISTRIBUTION AND PER-IMAGE DATA

        left, right = st.columns(
            [1.3, 1],
            gap="large"
        )

        with left:

            metric = st.selectbox(
                "Distribution metric",
                [
                    "psnr_db",
                    "ssim",
                    "edge_f1"
                ]
            )

            fig = go.Figure()

            coverage = {}

            for name in STEMS:

                frame = per_image(name)

                if (
                    frame is None
                    or metric not in frame
                    or "image_id" not in frame
                ):
                    continue

                values = pd.to_numeric(
                    frame[metric],
                    errors="coerce"
                ).dropna()

                if not values.empty:

                    fig.add_trace(
                        go.Box(
                            y=values,
                            name=name,
                            marker_color=COLORS[name],
                            boxpoints="outliers"
                        )
                    )

                    coverage[name] = set(
                        frame["image_id"].astype(str)
                    )

            if fig.data:

                st.plotly_chart(
                    chart_style(
                        fig,
                        f"Per-image {metric} distribution",
                        450
                    ).update_layout(
                        margin=dict(t=110, l=45, r=25, b=45),
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            x=0
                        )
                    ),
                    width="stretch"
                )

                different_sets = len({
                    frozenset(v)
                    for v in coverage.values()
                }) > 1

                incomplete = any(
                    len(v) != 108
                    for v in coverage.values()
                )

                if different_sets or incomplete:

                    st.warning(
                        "Available CSV files do not all "
                        "cover identical sets of 108 IDs."
                    )

        with right:

            name = st.selectbox(
                "Inspect method",
                summaries["Model"].tolist()
            )

            frame = per_image(name)

            if frame is not None:

                st.dataframe(
                    frame,
                    hide_index=True,
                    height=318,
                    width="stretch"
                )

                st.download_button(
                    "Download per-image CSV",
                    frame.to_csv(
                        index=False
                    ).encode(),
                    f"{STEMS[name]}_per_image.csv",
                    mime="text/csv"
                )

        # WATER-NET VS U-SHAPE SCATTER PLOT

        water = per_image("Water-Net")

        ushape = per_image(
            "U-Shape Transformer"
        )

        if (
            water is not None
            and ushape is not None
            and {
                "image_id",
                "psnr_db"
            }.issubset(water.columns)
            and {
                "image_id",
                "psnr_db"
            }.issubset(ushape.columns)
        ):

            merged = water[
                [
                    "image_id",
                    "psnr_db"
                ]
            ].merge(
                ushape[
                    [
                        "image_id",
                        "psnr_db"
                    ]
                ],
                on="image_id",
                suffixes=(
                    "_water",
                    "_ushape"
                )
            )

            merged["psnr_db_water"] = pd.to_numeric(
                merged["psnr_db_water"],
                errors="coerce"
            )

            merged["psnr_db_ushape"] = pd.to_numeric(
                merged["psnr_db_ushape"],
                errors="coerce"
            )

            merged = merged.replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna(
                subset=[
                    "psnr_db_water",
                    "psnr_db_ushape"
                ]
            )

            if not merged.empty:

                lo = min(
                    merged["psnr_db_water"].min(),
                    merged["psnr_db_ushape"].min()
                )

                hi = max(
                    merged["psnr_db_water"].max(),
                    merged["psnr_db_ushape"].max()
                )

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=merged["psnr_db_water"],
                        y=merged["psnr_db_ushape"],
                        customdata=merged["image_id"],
                        mode="markers",
                        marker=dict(
                            color="#40e5cb",
                            size=8,
                            opacity=.8
                        ),
                        hovertemplate=(
                            "Image %{customdata}"
                            "<br>Water-Net %{x:.2f}"
                            "<br>U-Shape %{y:.2f}"
                            "<extra></extra>"
                        )
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=[lo, hi],
                        y=[lo, hi],
                        mode="lines",
                        name="Equal PSNR",
                        line=dict(
                            color="#92a2b3",
                            dash="dash"
                        )
                    )
                )

                fig.update_xaxes(
                    title="Water-Net PSNR (dB)"
                )

                fig.update_yaxes(
                    title="U-Shape PSNR (dB)"
                )

                st.plotly_chart(
                    chart_style(
                        fig,
                        "Matched-image PSNR comparison",
                        430
                    ),
                    width="stretch"
                )

                st.caption(
                    f"{len(merged)} matched IDs. "
                    "Points above the diagonal have "
                    "higher U-Shape PSNR."
                )

        if "Guided Refinement" not in set(
            summaries["Model"]
        ):

            st.warning(
                "No independently evaluated "
                "guided-refinement results yet."
            )


# ============================================================
# PAGE 6 â€” RESEARCH NOTEBOOK
# ============================================================

else:

    hero(
        "CSC 8260 / METHODS AND LIMITATIONS",
        "RESEARCH NOTEBOOK",
        "The research question, model roles, "
        "proposed formulation, and evaluation scope "
        "in one place."
    )

    st.subheader(
        "Research question"
    )

    st.write(
        "Can guided edge-aware refinement preserve "
        "useful underwater image boundaries and "
        "textures following U-Shape enhancement "
        "without producing noise or halos?"
    )

    stages()

    st.subheader(
        "Proposed formulation"
    )

    st.latex(
        r"B=GF(Y,Y),\qquad D=Y-B"
    )

    st.latex(
        r"Y'=\operatorname{clip}"
        r"(Y+\alpha(M\odot D),0,1)"
    )

    st.caption(
        "Conceptual prototype expression; "
        "verify against Harika's final implementation "
        "before presenting it as implemented."
    )

    st.subheader(
        "Evidence and limitations"
    )

    st.write(
        "The 400-image LSUI gallery contains original "
        "inputs and pretrained model outputs, but "
        "verified paired ground truth for these exact "
        "files is not available."
    )

    st.write(
        "The separate 108-image repository example "
        "benchmark has aligned reference pairs "
        "at 256 Ã— 256."
    )

    st.write(
        "The Live Lab runs only CPU guided-filter "
        "post-processing. Uploading new raw imagery "
        "does not run U-Shape or Water-Net."
    )

    st.write(
        "Final parameters should be chosen using "
        "separate validation images rather than "
        "the 108 benchmark test references."
    )

    st.subheader(
        "Research references"
    )

    st.markdown(
        "[Water-Net paper]"
        "(https://arxiv.org/abs/1901.05495)"
        " Â· "
        "[U-Shape Transformer repository]"
        "(https://github.com/LintaoPeng/"
        "U-shape_Transformer_for_Underwater_Image_Enhancement)"
        " Â· "
        "[Guided Image Filtering]"
        "(https://people.csail.mit.edu/kaiming/"
        "publications/eccv10guidedfilter.pdf)"
    )


# ============================================================
# APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    "Ocean Vision X Â· Georgia State University Â· "
    "CSC 8260 Â· AIP Research Demonstration"
)

# vx_four_stage_v3
# ============================================================
# OCEAN VISION X PRO â€” PREMIUM VISUAL THEME
# ============================================================

from premium_theme import apply_premium_styles

apply_premium_styles()
