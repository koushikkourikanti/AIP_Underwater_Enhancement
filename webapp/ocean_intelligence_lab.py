
"""
OCEAN VISION X PRO — OCEAN INTELLIGENCE LAB

Four advanced research tools:
1. Cinematic Theater
2. Visual Forensics Pro
3. Performance Lab
4. Code Atlas

The gallery displays saved results only.
It does not run new neural-network inference.
"""

from pathlib import Path
from io import BytesIO
import base64
import json

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]

METHODS = [
    "Original",
    "Water-Net",
    "U-Shape Transformer",
    "Guided Refinement",
]

PATHS = {
    "Original": "data/lsui/original_split/LSUI/test",
    "Water-Net": "outputs/water_net_400",
    "U-Shape Transformer": "outputs/u_shape_400",
    "Guided Refinement": "outputs/guided_refinement_400",
}

SUMMARY_FILES = {
    "Original": ("original_256", "original_input_108"),
    "Water-Net": ("water_net_108", "water_net"),
    "U-Shape Transformer": ("u_shape_108", "u_shape"),
    "Guided Refinement": (
        "guided_refinement_108",
        "guided_refinement"
    ),
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COLORS = [
    "#b4c3d5",
    "#67e9d6",
    "#a4b0ff",
    "#ffd093",
]


# =========================================================
# IMAGE INDEXING
# =========================================================

@st.cache_data(show_spinner=False, ttl=60)
def index_directory(folder_name):
    folder = Path(folder_name)

    if not folder.is_dir():
        return {}

    return {
        file.stem.lower(): str(file)
        for file in sorted(folder.iterdir())
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    }


def load_gallery():
    folders = {
        model: index_directory(str(ROOT / PATHS[model]))
        for model in METHODS
    }

    shared = set.intersection(
        *(set(folders[model]) for model in METHODS)
    )

    image_ids = sorted(
        shared,
        key=lambda value: (
            (0, int(value))
            if value.isdigit()
            else (1, value)
        ),
    )

    return folders, image_ids


# =========================================================
# IMAGE PREVIEW HELPERS
# =========================================================

@st.cache_data(show_spinner=False, max_entries=80)
def preview_b64(filename, modified_ns):
    with Image.open(filename) as opened:
        image = ImageOps.exif_transpose(
            opened
        ).convert("RGB")

        image = ImageOps.contain(
            image,
            (880, 550),
            Image.Resampling.LANCZOS,
        )

        canvas = Image.new(
            "RGB",
            (880, 550),
            (6, 22, 34),
        )

        canvas.paste(
            image,
            (
                (880 - image.width) // 2,
                (550 - image.height) // 2,
            ),
        )

    buffer = BytesIO()
    canvas.save(buffer, "JPEG", quality=83)

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def load_visual_rgb(filename):
    """
    Center-cropped visualization only.
    Not used to calculate benchmark metrics.
    """
    with Image.open(filename) as opened:
        image = ImageOps.fit(
            ImageOps.exif_transpose(
                opened
            ).convert("RGB"),
            (384, 384),
            method=Image.Resampling.LANCZOS,
        )

        return np.asarray(image)


# =========================================================
# BENCHMARK HELPERS
# =========================================================

def find_summary(model):
    folders = [
        ROOT / "evaluation/results_108_consistent",
        ROOT / "evaluation/results_108",
    ]

    for folder in folders:
        for stem in SUMMARY_FILES[model]:
            file = folder / f"{stem}_summary.json"

            if file.is_file():
                return file

    return None


def read_summary(model):
    file = find_summary(model)

    if file is None:
        return None

    return json.loads(file.read_text(encoding="utf-8"))


# =========================================================
# PREMIUM STYLING
# =========================================================

def apply_lab_styles():
    st.html(
        """
        <style>
        .oxp-hero {
            position: relative;
            overflow: hidden;
            padding: 29px 32px;
            margin: 5px 0 26px;
            border-radius: 26px;

            background:
                radial-gradient(
                    circle at 90% 0%,
                    rgba(69,230,217,.18),
                    transparent 37%
                ),
                linear-gradient(
                    120deg,
                    #081a2b,
                    #0d2a40 65%,
                    #0b2535
                );

            border: 1px solid #2c5d6b;
            box-shadow: 0 24px 65px #01081470;
        }

        .oxp-hero::after {
            content: "";
            position: absolute;
            width: 250px;
            height: 250px;
            right: -65px;
            top: -110px;
            border: 2px solid #6beedd33;
            border-radius: 50%;
            box-shadow: 0 0 0 36px #6beedd0d;
            animation: oxpFloat 12s ease-in-out
                infinite alternate;
            pointer-events: none;
        }

        .oxp-brow {
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 3px;
            color: #75f5dc;
        }

        .oxp-title {
            font-size: clamp(28px,3.5vw,48px);
            color: white;
            font-weight: 800;
            letter-spacing: -1.5px;
            margin: 12px 0 8px;
        }

        .oxp-desc {
            color: #b8d5dc;
            max-width: 750px;
            line-height: 1.65;
            font-size: 14px;
        }

        .oxp-chip {
            display: inline-block;
            border: 1px solid #58c9ba66;
            border-radius: 22px;
            background: #0a334250;
            color: #a6f7e9;
            padding: 6px 11px;
            font-size: 11px;
            margin: 15px 8px 0 0;
        }

        @keyframes oxpFloat {
            from { transform: translateY(0); }
            to { transform: translate(-25px, 45px); }
        }

        @media (prefers-reduced-motion: reduce) {
            .oxp-hero::after {
                animation: none;
            }
        }
        </style>

        <section class="oxp-hero">
            <div class="oxp-brow">
                OCEAN VISION X PRO / RESEARCH OPERATIONS
            </div>

            <div class="oxp-title">
                Ocean Intelligence Lab
            </div>

            <div class="oxp-desc">
                Explore four enhancement stages, inspect
                structural differences, examine scientific
                performance and present the Python code
                behind the research.
            </div>

            <span class="oxp-chip">
                400-image visual gallery
            </span>

            <span class="oxp-chip">
                108 paired benchmark examples
            </span>

            <span class="oxp-chip">
                Real saved model outputs
            </span>
        </section>
        """
    )


# =========================================================
# CINEMATIC FOUR-MODEL PLAYER
# =========================================================

def render_cinematic_player(folders, image_id, seconds):

    names = [
        "ORIGINAL",
        "WATER-NET",
        "U-SHAPE",
        "GUIDED REFINEMENT",
    ]

    frames = []

    for index, model in enumerate(METHODS):
        path = Path(folders[model][image_id])

        encoded = preview_b64(
            str(path),
            path.stat().st_mtime_ns,
        )

        frames.append(
            '<div class="frame">'
            f'<img src="data:image/jpeg;base64,{encoded}" '
            f'alt="Saved model stage {names[index]}">'
            '<div class="label">'
            f'0{index + 1} · {names[index]}'
            '</div></div>'
        )

    markup = """
    <!doctype html>
    <html lang="en">

    <head>
    <style>
    * {
        box-sizing: border-box;
    }

    body {
        margin: 0;
        background: #081b2b;
        color: #e9ffff;
        font-family: Arial, sans-serif;
    }

    .view {
        height: 480px;
        position: relative;
        overflow: hidden;
        border-radius: 20px;
        border: 1px solid #3a7985;

        background: radial-gradient(
            circle at center,
            #10394c,
            #061520 75%
        );
    }

    .frame {
        position: absolute;
        inset: 0;
        opacity: 0;

        display: flex;
        align-items: center;
        justify-content: center;

        transition: opacity .95s ease;
    }

    .frame.on {
        opacity: 1;
    }

    .frame img {
        width: 100%;
        height: 100%;
        object-fit: contain;
    }

    .label {
        position: absolute;
        left: 18px;
        bottom: 20px;

        padding: 10px 15px;
        border-radius: 10px;

        background: #061b2de6;
        border: 1px solid #69d9cb66;

        font-weight: bold;
        letter-spacing: 1.3px;
        font-size: 13px;
    }

    .scan {
        position: absolute;
        inset: 0;
        pointer-events: none;

        background: linear-gradient(
            180deg,
            transparent 49%,
            #75ffea21 50%,
            transparent 51%
        );

        background-size: 100% 220%;
        animation: scan 9s linear infinite;
    }

    @keyframes scan {
        to {
            background-position: 0 220%;
        }
    }

    .controls {
        display: flex;
        gap: 12px;
        align-items: center;
        flex-wrap: wrap;
        padding: 12px 0;
    }

    button {
        padding: 10px 14px;
        background: #103a4c;
        border: 1px solid #3c8a8d;
        border-radius: 12px;
        color: #e1fffa;
        cursor: pointer;
    }

    button:hover {
        border-color: #85eddd;
    }

    .dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #315e68;
        display: inline-block;
        margin-right: 7px;
    }

    .dot.on {
        background: #7af9e2;
        box-shadow: 0 0 12px #63fae4;
    }

    .meta {
        font-size: 12px;
        color: #9ec5cb;
        margin-left: auto;
    }

    @media (max-width: 700px) {
        .view { height: 330px; }
    }

    @media (prefers-reduced-motion: reduce) {
        .frame { transition: none; }
        .scan { animation: none; }
    }
    </style>
    </head>

    <body>

        <div class="view">
            __FRAMES__
            <div class="scan"></div>
        </div>

        <div class="controls">
            <button id="toggle">⏸ Pause</button>
            <button id="prev">◀ Previous stage</button>
            <button id="next">Next stage ▶</button>

            <span id="dots"></span>

            <span class="meta">
                Saved model outputs · visual playback only
            </span>
        </div>

        <script>
        const frames = Array.from(
            document.querySelectorAll(".frame")
        );

        const dots = document.getElementById("dots");

        let position = 0;
        let playing = true;

        const interval = __INTERVAL__;

        const dotItems = frames.map(() => {
            const element = document.createElement("span");
            element.className = "dot";
            dots.appendChild(element);
            return element;
        });

        function show(index) {
            position = (
                index + frames.length
            ) % frames.length;

            frames.forEach((frame, number) => {
                frame.classList.toggle(
                    "on",
                    number === position
                );
            });

            dotItems.forEach((dot, number) => {
                dot.classList.toggle(
                    "on",
                    number === position
                );
            });
        }

        setInterval(() => {
            if (playing) {
                show(position + 1);
            }
        }, interval);

        document.getElementById(
            "toggle"
        ).onclick = event => {
            playing = !playing;

            event.target.textContent = playing
                ? "⏸ Pause"
                : "▶ Play";
        };

        document.getElementById(
            "prev"
        ).onclick = () => show(position - 1);

        document.getElementById(
            "next"
        ).onclick = () => show(position + 1);

        show(0);
        </script>
    </body>
    </html>
    """

    markup = markup.replace(
        "__FRAMES__",
        "".join(frames),
    )

    markup = markup.replace(
        "__INTERVAL__",
        str(int(seconds * 1000)),
    )

    components.html(
        markup,
        height=550,
        scrolling=False,
    )


def cinematic_theater(folders, ids):

    st.subheader("Cinematic Restoration Theater")

    if not ids:
        st.warning(
            "Matching images were not found across "
            "all four model folders."
        )
        return

    selector, speed = st.columns([4, 1])

    with selector:
        image_id = st.selectbox(
            "Gallery image ID",
            ids,
            index=ids.index("1003") if "1003" in ids else 0,
            key="oxp_theater_image",
        )

    with speed:
        seconds = st.select_slider(
            "Seconds per stage",
            options=[2, 3, 4, 5, 6, 8],
            value=4,
        )

    render_cinematic_player(
        folders,
        image_id,
        seconds,
    )

    st.caption(
        "This is an animated presentation of genuine "
        "saved model outputs. It does not run new "
        "Water-Net or U-Shape inference."
    )

    columns = st.columns(4)

    for column, model in zip(columns, METHODS):
        with column:
            st.caption(model)
            st.image(
                folders[model][image_id],
                use_container_width=True,
            )


# =========================================================
# ADVANCED VISUAL FORENSICS
# =========================================================

def visual_forensics(folders, ids):

    st.subheader("Structural Detail & Edge Forensics")

    st.caption(
        "Explore visual differences between saved results."
    )

    if not ids:
        st.warning("Matching gallery images unavailable.")
        return

    a, b = st.columns(2)

    with a:
        image_id = st.selectbox(
            "Image ID",
            ids,
            index=ids.index("1003") if "1003" in ids else 0,
            key="oxp_forensic_image",
        )

    with b:
        model = st.selectbox(
            "Compare against U-Shape",
            ["Guided Refinement", "Water-Net"],
        )

    baseline = load_visual_rgb(
        folders["U-Shape Transformer"][image_id]
    )

    enhanced = load_visual_rgb(
        folders[model][image_id]
    )

    difference = np.abs(
        baseline.astype(np.float32)
        - enhanced.astype(np.float32)
    ).mean(axis=2)

    # Visualization amplification, not a quality metric.
    enhanced_difference = np.uint8(
        np.clip(difference * 5, 0, 255)
    )

    heatmap = cv2.applyColorMap(
        enhanced_difference,
        cv2.COLORMAP_TURBO,
    )

    baseline_gray = cv2.cvtColor(
        baseline,
        cv2.COLOR_RGB2GRAY,
    )

    enhanced_gray = cv2.cvtColor(
        enhanced,
        cv2.COLOR_RGB2GRAY,
    )

    edges_baseline = cv2.Canny(
        baseline_gray, 100, 200
    )

    edges_enhanced = cv2.Canny(
        enhanced_gray, 100, 200
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.image(
            baseline,
            caption="U-Shape · visualization crop",
            use_container_width=True,
        )

    with c2:
        st.image(
            enhanced,
            caption=f"{model} · visualization crop",
            use_container_width=True,
        )

    with c3:
        st.image(
            cv2.cvtColor(
                heatmap,
                cv2.COLOR_BGR2RGB
            ),
            caption="Amplified difference heatmap",
            use_container_width=True,
        )

    d1, d2 = st.columns(2)

    with d1:
        st.image(
            edges_baseline,
            caption="U-Shape Canny edges",
            use_container_width=True,
        )

    with d2:
        st.image(
            edges_enhanced,
            caption=f"{model} Canny edges",
            use_container_width=True,
        )

    figure = go.Figure()

    for name, grayscale, color in [
        ("U-Shape", baseline_gray, COLORS[2]),
        (model, enhanced_gray, COLORS[3]),
    ]:

        frequencies = np.histogram(
            grayscale,
            bins=64,
            range=(0, 256),
        )[0]

        figure.add_trace(
            go.Scatter(
                x=np.arange(64) * 4 + 2,
                y=frequencies,
                mode="lines",
                name=name,
                line=dict(color=color, width=2),
            )
        )

    figure.update_layout(
        title="Grayscale Intensity Distribution",
        template="plotly_dark",
        height=350,
        xaxis_title="Intensity (0–255)",
        yaxis_title="Pixel frequency",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=60, b=30),
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    st.caption(
        "The diagnostic images are center-cropped to "
        "384×384 for display. Differences may be affected "
        "by image alignment. These plots are not used to "
        "calculate benchmark PSNR, SSIM, or Edge F1."
    )


# =========================================================
# ADVANCED BENCHMARK ANALYTICS
# =========================================================

def performance_lab():

    st.subheader("Performance Command Center")

    rows = []
    source_folders = []

    for model in METHODS:
        summary = read_summary(model)
        path = find_summary(model)

        if summary is None:
            continue

        source_folders.append(str(path.parent))

        rows.append({
            "Method": model,
            "Images": int(
                summary.get("evaluated_pairs", 0)
            ),
            "PSNR (dB)": float(
                summary.get("mean_psnr_db", np.nan)
            ),
            "SSIM": float(
                summary.get("mean_ssim", np.nan)
            ),
            "Edge F1": float(
                summary.get("mean_edge_f1", np.nan)
            ),
        })

    if not rows:
        st.warning(
            "No evaluation summaries found under "
            "evaluation/results_108_consistent or "
            "evaluation/results_108."
        )
        return

    data = pd.DataFrame(rows)

    st.caption(
        "Results belong to the separate 108-image "
        "paired-reference benchmark, not the 400-image "
        "LSUI visual gallery."
    )

    if len(set(source_folders)) > 1:
        st.warning(
            "Summaries were loaded from different result "
            "directories. Check preprocessing consistency "
            "before interpreting direct comparisons."
        )

    st.dataframe(
        data.round(4),
        hide_index=True,
        use_container_width=True,
    )

    metric = st.radio(
        "Select a performance metric",
        ["PSNR (dB)", "SSIM", "Edge F1"],
        horizontal=True,
    )

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=data["Method"],
            y=data[metric],
            marker_color=COLORS[:len(data)],
            text=[
                f"{value:.4f}"
                for value in data[metric]
            ],
            textposition="outside",
        )
    )

    ymax = float(data[metric].max())

    figure.update_layout(
        title=f"Mean {metric} · Paired Benchmark",
        height=440,
        template="plotly_dark",
        showlegend=False,
        yaxis=dict(range=[0, ymax * 1.18]),
        margin=dict(l=25, r=25, t=65, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    a, b = st.columns(2)

    with a:
        first_model = st.selectbox(
            "Compare method A",
            list(data["Method"]),
            index=1 if len(data) > 1 else 0,
        )

    with b:
        second_model = st.selectbox(
            "Compare method B",
            list(data["Method"]),
            index=len(data) - 1,
        )

    if first_model != second_model:

        indexed = data.set_index("Method")

        metric_names = [
            "PSNR (dB)",
            "SSIM",
            "Edge F1",
        ]

        difference = (
            indexed.loc[second_model, metric_names]
            - indexed.loc[first_model, metric_names]
        )

        st.write(
            f"**Difference: {second_model} − {first_model}**"
        )

        comparison = pd.DataFrame({
            "Metric": metric_names,
            "Difference": difference.values,
        })

        st.dataframe(
            comparison.round(5),
            hide_index=True,
            use_container_width=True,
        )

    st.info(
        "The evaluation depends on correct reference "
        "authenticity and geometric alignment. Resizing "
        "references to 256×256 does not independently "
        "prove their alignment."
    )


# =========================================================
# CODE ATLAS — LIVE CLASSROOM PRESENTATION
# =========================================================

def code_atlas():

    st.subheader("Code Atlas")

    st.caption(
        "Read-only source-code viewer for your project."
    )

    files = {
        "Guided Refinement":
            ROOT / "scripts/guided_edge_refinement.py",

        "Evaluation Metrics":
            ROOT / "evaluation/metrics.py",

        "Evaluation Pipeline":
            ROOT / "evaluation/run_eval.py",

        "Water-Net Inference":
            ROOT / "scripts/run_waternet_108.py",

        "U-Shape Inference":
            ROOT / "scripts/run_ushape_108.py",

        "Premium Application":
            ROOT / "webapp/streamlit_app_premium.py",

        "Restoration Studio":
            ROOT / "webapp/restoration_studio_pro.py",
    }

    selected = st.selectbox(
        "Choose Python file",
        list(files),
    )

    path = files[selected]

    if not path.is_file():
        st.warning(
            f"File unavailable: {path.relative_to(ROOT)}"
        )
        return

    code_text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = code_text.splitlines()

    st.caption(
        f"{path.relative_to(ROOT)} · "
        f"{len(lines)} lines"
    )

    if len(lines) > 30:
        upper = min(len(lines), 400)

        show_count = st.slider(
            "Lines to display",
            min_value=30,
            max_value=upper,
            value=min(upper, 160),
            step=1,
        )
    else:
        show_count = len(lines)

    numbered = "\n".join(
        f"{number:>4}  {line}"
        for number, line in enumerate(
            lines[:show_count],
            start=1,
        )
    )

    st.code(
        numbered,
        language="python",
    )

    st.caption(
        "This view reads your local project files. "
        "It does not execute them. Review the source "
        "for sensitive information before projecting it."
    )


# =========================================================
# MAIN OCEAN INTELLIGENCE LAB
# =========================================================

def render_ocean_intelligence_lab():

    apply_lab_styles()

    folders, image_ids = load_gallery()

    theater, forensics, analytics, code = st.tabs([
        "🎬 Cinematic Theater",
        "🔎 Forensics Pro",
        "📊 Performance Lab",
        "💻 Code Atlas",
    ])

    with theater:
        cinematic_theater(folders, image_ids)

    with forensics:
        visual_forensics(folders, image_ids)

    with analytics:
        performance_lab()

    with code:
        code_atlas()


# =========================================================
# STANDALONE TEST ENTRY POINT
# =========================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="Ocean Vision X Pro | Intelligence Lab",
        page_icon="🌊",
        layout="wide",
    )

    render_ocean_intelligence_lab()
