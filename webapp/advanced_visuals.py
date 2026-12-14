
"""Scientific visualization tools for the AIP dashboard."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageOps
import streamlit as st


# ==========================================================
# IMAGE HELPERS
# ==========================================================

def sort_ids(ids):
    return sorted(
        ids,
        key=lambda s: (0, int(s))
        if s.isdigit() else (1, s)
    )


def load_preview(path):
    """Load and align image for on-screen comparison."""

    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        rgb = rgb.resize(
            (256, 256),
            Image.Resampling.BILINEAR
        )

        return np.asarray(rgb)


def detect_edges(rgb):
    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    return cv2.Canny(
        gray,
        100,
        200
    )


def difference_heatmap(a, b):
    difference = np.mean(
        np.abs(
            a.astype(np.float32)
            - b.astype(np.float32)
        ),
        axis=2
    )

    colors = cv2.applyColorMap(
        np.uint8(
            np.clip(difference * 4, 0, 255)
        ),
        cv2.COLORMAP_TURBO
    )

    colors = cv2.cvtColor(
        colors,
        cv2.COLOR_BGR2RGB
    )

    return colors, difference


# ==========================================================
# PLOTLY CHART STYLING
# ==========================================================

def style_chart(fig, height=330):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8,23,38,0.50)",
        margin=dict(
            l=20,
            r=15,
            t=35,
            b=25
        ),
        font=dict(color="#d9edf3"),
        legend=dict(
            orientation="h",
            y=1.15,
            x=0
        ),
        hovermode="x unified"
    )

    fig.update_xaxes(showgrid=False)

    fig.update_yaxes(
        gridcolor="rgba(150,200,210,0.11)"
    )

    return fig


# ==========================================================
# LUMINANCE HISTOGRAM
# ==========================================================

def luminance_histogram(a, b, a_name, b_name):
    gray_a = cv2.cvtColor(
        a,
        cv2.COLOR_RGB2GRAY
    )

    gray_b = cv2.cvtColor(
        b,
        cv2.COLOR_RGB2GRAY
    )

    fig = go.Figure()

    for image, name, color in [
        (gray_a, a_name, "#2dd9bc"),
        (gray_b, b_name, "#7b9bff")
    ]:
        counts, bins = np.histogram(
            image,
            bins=64,
            range=(0, 256)
        )

        fig.add_trace(
            go.Scatter(
                x=(bins[:-1] + bins[1:]) / 2,
                y=counts,
                name=name,
                mode="lines",
                line=dict(
                    color=color,
                    width=2.5
                )
            )
        )

    fig.update_layout(
        title="Luminance Distribution",
        xaxis_title="Pixel intensity (0–255)",
        yaxis_title="Pixel count"
    )

    return style_chart(fig)


# ==========================================================
# BENCHMARK DISTRIBUTION PLOT
# ==========================================================

def benchmark_plot(results_dir, metric):
    sources = [
        (
            "Original",
            "original_256",
            "#90a4ae"
        ),
        (
            "Water-Net",
            "water_net_108",
            "#28cfb2"
        ),
        (
            "U-Shape",
            "u_shape_108",
            "#829aff"
        ),
        (
            "Guided Refinement",
            "guided_refinement_108",
            "#ffbc6e"
        )
    ]

    fig = go.Figure()
    counts = {}

    for name, prefix, color in sources:
        path = (
            Path(results_dir)
            / f"{prefix}_per_image.csv"
        )

        if not path.exists():
            continue

        try:
            df = pd.read_csv(path)

            if metric not in df.columns:
                continue

            values = pd.to_numeric(
                df[metric],
                errors="coerce"
            ).dropna()

            if values.empty:
                continue

            counts[name] = len(values)

            fig.add_trace(
                go.Box(
                    y=values,
                    name=name,
                    marker_color=color,
                    boxpoints="outliers"
                )
            )

        except (
            OSError,
            ValueError,
            pd.errors.ParserError
        ):
            continue

    fig.update_layout(
        title="Per-Image Score Distribution",
        yaxis_title=metric.upper(),
        hovermode="closest"
    )

    return style_chart(fig, 380), counts


# ==========================================================
# MAIN VISUALIZATION PAGE
# ==========================================================

def render_advanced_visuals(
    image_sets,
    experiment_name,
    results_dir
):

    # ------------------------------------------------------
    # ADVANCED HEADER
    # ------------------------------------------------------

    st.markdown(
        """
        <style>
        .viz-banner {
            padding: 25px 28px;
            border-radius: 18px;
            background: linear-gradient(
                120deg,
                #062132,
                #075467
            );
            border: 1px solid #208b96;
            margin: 15px 0 18px 0;
        }

        .viz-banner b {
            font-size: 1.55rem;
            color: #e5fff9;
        }

        .viz-banner p {
            color: #c8eaef;
            margin-top: 7px;
        }

        .viz-node {
            border: 1px solid #357582;
            border-radius: 12px;
            padding: 15px;
            background: #102c3f;
            text-align: center;
            min-height: 95px;
            transition: transform .2s;
        }

        .viz-node:hover {
            transform: translateY(-4px);
        }

        .viz-node small {
            color: #88cbd4;
        }

        @media (prefers-reduced-motion: reduce) {
            .viz-node {
                transition: none;
            }
        }
        </style>

        <div class="viz-banner">
            <b>🔬 Scientific Visualization Studio</b>
            <p>
                Analyze spatial details, image changes,
                edge structures and benchmark distributions.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # RESEARCH ARCHITECTURE
    # ------------------------------------------------------

    st.subheader("Research Processing Architecture")

    cards = st.columns(4)

    titles = [
        "01 · Underwater Input",
        "02 · U-Shape Transformer",
        "03 · Guided Refinement",
        "04 · Image Evaluation"
    ]

    descriptions = [
        "Absorption and scattering",
        "Neural image enhancement",
        "Proposed edge preservation",
        "PSNR · SSIM · Edge F1"
    ]

    for col, title, description in zip(
        cards,
        titles,
        descriptions
    ):
        with col:
            st.markdown(
                f"""
                <div class="viz-node">
                    <b>{title}</b>
                    <p><small>{description}</small></p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.caption(
        "Water-Net is a parallel comparison baseline, "
        "not an input to U-Shape Transformer. "
        "The guided-refinement stage will be verified "
        "against Harika's implementation."
    )

    st.divider()

    # ------------------------------------------------------
    # MODEL SELECTION
    # ------------------------------------------------------

    available_models = [
        name
        for name, images in image_sets.items()
        if images
    ]

    if len(available_models) < 2:
        st.info(
            "At least two available model image folders "
            "are required for visual diagnostics."
        )
        return

    model_a = st.selectbox(
        "Reference View A",
        available_models,
        index=0,
        key="viz_model_a"
    )

    model_b_options = [
        name
        for name in available_models
        if name != model_a
    ]

    preferred = (
        "U-Shape Transformer"
        if "U-Shape Transformer" in model_b_options
        else model_b_options[0]
    )

    model_b = st.selectbox(
        "Comparison View B",
        model_b_options,
        index=model_b_options.index(preferred),
        key="viz_model_b"
    )

    common_ids = sort_ids(
        set(image_sets[model_a])
        & set(image_sets[model_b])
    )

    if not common_ids:
        st.info(
            "No matching image IDs found for "
            "these two models."
        )
        return

    image_id = st.selectbox(
        "Select Image for Analysis",
        common_ids,
        key=f"viz_image_{experiment_name}"
    )

    # ------------------------------------------------------
    # IMAGE PROCESSING
    # ------------------------------------------------------

    try:
        image_a = load_preview(
            image_sets[model_a][image_id]
        )

        image_b = load_preview(
            image_sets[model_b][image_id]
        )

    except (OSError, ValueError) as error:
        st.error(
            f"Could not load images: {error}"
        )
        return

    edges_a = detect_edges(image_a)
    edges_b = detect_edges(image_b)

    heatmap, difference = difference_heatmap(
        image_a,
        image_b
    )

    gray_a = cv2.cvtColor(
        image_a,
        cv2.COLOR_RGB2GRAY
    )

    gray_b = cv2.cvtColor(
        image_b,
        cv2.COLOR_RGB2GRAY
    )

    # ------------------------------------------------------
    # DIAGNOSTIC METRICS
    # ------------------------------------------------------

    st.subheader("Image Diagnostics")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Mean RGB Difference",
        f"{difference.mean():.2f} / 255"
    )

    m2.metric(
        f"{model_a} Brightness",
        f"{gray_a.mean():.1f}"
    )

    m3.metric(
        f"{model_b} Brightness",
        f"{gray_b.mean():.1f}"
    )

    m4.metric(
        "Pixels Changed > 20",
        f"{(difference > 20).mean() * 100:.1f}%"
    )

    # ------------------------------------------------------
    # SIDE-BY-SIDE IMAGE DISPLAY
    # ------------------------------------------------------

    left, right = st.columns(2)

    with left:
        st.markdown(f"**A · {model_a}**")

        st.image(
            image_a,
            use_container_width=True
        )

    with right:
        st.markdown(f"**B · {model_b}**")

        st.image(
            image_b,
            use_container_width=True
        )

    st.caption(
        "Images are resized to 256 × 256 for "
        "visual diagnostics. The values above "
        "describe differences, not image quality. "
        "They are not PSNR or SSIM benchmarks."
    )

    # ------------------------------------------------------
    # VISUAL ANALYSIS TABS
    # ------------------------------------------------------

    edge_tab, zoom_tab, hist_tab = st.tabs([
        "Spatial Changes & Edges",
        "Fine-Detail Inspector",
        "Pixel Statistics"
    ])

    # ======================================================
    # EDGE MAP AND DIFFERENCE HEATMAP
    # ======================================================

    with edge_tab:

        columns = st.columns(3)

        with columns[0]:
            st.markdown(
                "**Absolute-Difference Heatmap**"
            )

            st.image(
                heatmap,
                use_container_width=True
            )

        with columns[1]:
            st.markdown(
                f"**Canny Edges · {model_a}**"
            )

            st.image(
                edges_a,
                use_container_width=True
            )

        with columns[2]:
            st.markdown(
                f"**Canny Edges · {model_b}**"
            )

            st.image(
                edges_b,
                use_container_width=True
            )

        st.caption(
            "The heatmap highlights pixel differences. "
            "Canny edges use thresholds 100 and 200. "
            "Brighter differences do not automatically "
            "indicate an improvement."
        )

    # ======================================================
    # FINE-DETAIL ZOOM INSPECTOR
    # ======================================================

    with zoom_tab:

        st.markdown(
            "Select a small image region and "
            "inspect the pixels in detail."
        )

        crop_size = st.slider(
            "Region Size (pixels)",
            min_value=32,
            max_value=128,
            value=64,
            step=16,
            key="viz_crop_size"
        )

        x = st.slider(
            "Region X Position",
            0,
            256 - crop_size,
            (256 - crop_size) // 2,
            key="viz_crop_x"
        )

        y = st.slider(
            "Region Y Position",
            0,
            256 - crop_size,
            (256 - crop_size) // 2,
            key="viz_crop_y"
        )

        crop_a = Image.fromarray(
            image_a[
                y:y + crop_size,
                x:x + crop_size
            ]
        ).resize(
            (320, 320),
            Image.Resampling.NEAREST
        )

        crop_b = Image.fromarray(
            image_b[
                y:y + crop_size,
                x:x + crop_size
            ]
        ).resize(
            (320, 320),
            Image.Resampling.NEAREST
        )

        zoom_left, zoom_right = st.columns(2)

        with zoom_left:
            st.markdown(f"**{model_a} — Zoomed**")

            st.image(
                crop_a,
                use_container_width=True
            )

        with zoom_right:
            st.markdown(f"**{model_b} — Zoomed**")

            st.image(
                crop_b,
                use_container_width=True
            )

        st.caption(
            "Nearest-neighbor enlargement preserves "
            "the visible pixel structure. "
            "It does not generate additional detail."
        )

    # ======================================================
    # LUMINANCE HISTOGRAM
    # ======================================================

    with hist_tab:

        fig = luminance_histogram(
            image_a,
            image_b,
            model_a,
            model_b
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "The histogram describes intensity "
            "distribution, not reference-based "
            "enhancement quality."
        )

    # ------------------------------------------------------
    # BENCHMARK SCORE DISTRIBUTIONS
    # ------------------------------------------------------

    st.divider()

    st.subheader(
        "108-Image Benchmark Score Distributions"
    )

    st.caption(
        "These charts use the separate 108 paired "
        "repository examples, evaluated at 256 × 256. "
        "They are not results for the 400-image experiment."
    )

    selected_metric = st.selectbox(
        "Explore Evaluation Metric",
        ["psnr_db", "ssim", "edge_f1"],
        key="viz_metric"
    )

    fig, counts = benchmark_plot(
        results_dir,
        selected_metric
    )

    if counts:
        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if (
            len(set(counts.values())) != 1
            or any(n != 108 for n in counts.values())
        ):
            st.warning(
                "Image counts differ. Verify that "
                "all evaluated methods use exactly "
                "the same reference image IDs."
            )

        st.caption(
            "Hover over the boxes to inspect "
            "score distributions and outliers. "
            "Unusual cases are useful for failure analysis."
        )

    else:
        st.info(
            "Per-image benchmark CSV files "
            "were not found."
        )
