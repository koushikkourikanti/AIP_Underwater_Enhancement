
from pathlib import Path
from io import BytesIO
from html import escape
import base64
import mimetypes

import streamlit as st
from streamlit.components.v1 import html as show_html
from PIL import Image, ImageOps

from premium_theme import apply_premium_styles


# ==========================================================
# 1. PROJECT PATHS — REAL SAVED IMAGES
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

FOLDERS = {
    "Original": ROOT / "data/lsui/original_split/LSUI/test",
    "Water-Net": ROOT / "outputs/water_net_400",
    "U-Shape Transformer": ROOT / "outputs/u_shape_400",
    "Guided Refinement": ROOT / "outputs/guided_refinement_400",
}

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
PREVIEW_SIZE = (1120, 700)


def index_images(folder: Path) -> dict[str, Path]:
    """Match model outputs by filename stem, not file extension."""
    if not folder.is_dir():
        return {}

    return {
        p.stem: p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    }


def natural_id_key(image_id: str):
    return (0, int(image_id)) if image_id.isdigit() else (1, image_id)


# ==========================================================
# 2. CACHED LARGE PREVIEW — IMAGE DATA IS NOT MODIFIED
# ==========================================================

@st.cache_data(show_spinner=False, max_entries=48)
def preview_b64(filename: str, modified_ns: int) -> str:
    """
    Upscale small previews, preserving aspect ratio without cropping.

    The letterboxed display canvas keeps the comparison aligned onscreen.
    Original image files on disk are never changed.
    """
    with Image.open(filename) as opened:
        image = ImageOps.contain(
            opened.convert("RGB"),
            PREVIEW_SIZE,
            method=Image.Resampling.LANCZOS,
        )

        canvas = Image.new("RGB", PREVIEW_SIZE, (5, 20, 32))
        x = (PREVIEW_SIZE[0] - image.width) // 2
        y = (PREVIEW_SIZE[1] - image.height) // 2
        canvas.paste(image, (x, y))

    buffer = BytesIO()
    canvas.save(buffer, format="JPEG", quality=90, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


# ==========================================================
# 3. PREMIUM HEADER — st.html RENDERS HTML, NOT MARKDOWN
# ==========================================================

def render_header() -> None:
    st.html(
        """
        <style>
        .pro-hero {
            position: relative;
            overflow: hidden;
            padding: 30px 34px;
            margin-bottom: 20px;
            border: 1px solid rgba(112, 234, 223, .29);
            border-radius: 24px;
            background:
                radial-gradient(circle at 89% 12%, rgba(38, 205, 198, .18), transparent 34%),
                linear-gradient(110deg, rgba(9, 35, 54, .97), rgba(8, 29, 48, .90));
            box-shadow: 0 24px 60px rgba(0, 0, 0, .17);
        }
        .pro-hero::after {
            content: "";
            position: absolute;
            width: 290px;
            height: 290px;
            right: -110px;
            top: -190px;
            border: 2px solid rgba(91, 239, 217, .16);
            border-radius: 50%;
            box-shadow: 0 0 0 36px rgba(91, 239, 217, .035);
            pointer-events: none;
        }
        .pro-eyebrow {
            font-size: 11px;
            font-weight: 800;
            letter-spacing: .20em;
            color: #7ce9db;
            text-transform: uppercase;
        }
        .pro-hero h1 {
            margin: 12px 0 9px;
            font-size: clamp(27px, 3.4vw, 44px);
            line-height: 1.1;
            letter-spacing: -.04em;
            color: #f2ffff;
        }
        .pro-hero p {
            max-width: 760px;
            margin: 0;
            color: #b9d5dd;
            font-size: 15px;
            line-height: 1.65;
        }
        @media (prefers-reduced-motion: no-preference) {
            .pro-hero { animation: pro-enter .65s ease-out both; }
            @keyframes pro-enter {
                from { opacity: 0; transform: translateY(9px); }
                to { opacity: 1; transform: translateY(0); }
            }
        }
        </style>
        <section class="pro-hero">
            <div class="pro-eyebrow">Ocean Vision X Pro / Restoration Studio</div>
            <h1>See every detail. Compare every method.</h1>
            <p>Explore authentic saved Water-Net, U-Shape Transformer, and
            Guided Refinement outputs with interactive before/after inspection.</p>
        </section>
        """
    )


# ==========================================================
# 4. INTERACTIVE HTML VIEWER
# ==========================================================

def render_comparison(
    before: str,
    after: str,
    before_name: str,
    after_name: str,
    zoom: float,
) -> None:

    viewer = r"""
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width,initial-scale=1">
      <style>
        * { box-sizing: border-box; }
        html, body {
            margin: 0;
            padding: 0;
            color: #eaffff;
            background: transparent;
            font-family: Inter, "Segoe UI", Arial, sans-serif;
        }
        .stage {
            position: relative;
            isolation: isolate;
            height: 590px;
            width: 100%;
            overflow: hidden;
            border-radius: 22px;
            background: #061824;
            border: 1px solid rgba(106, 235, 225, .38);
            box-shadow: 0 18px 55px rgba(0, 0, 0, .28);
        }
        .stage::after {
            content: "";
            position: absolute;
            inset: 0;
            z-index: 2;
            box-shadow: inset 0 0 80px rgba(1, 12, 24, .26);
            pointer-events: none;
        }
        .photo {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            transform: scale(__ZOOM__);
            transform-origin: center;
            user-select: none;
            pointer-events: none;
            transition: transform .4s ease;
        }
        #after {
            clip-path: inset(0 0 0 50%);
        }
        .divider {
            position: absolute;
            z-index: 4;
            top: 0;
            bottom: 0;
            left: 50%;
            width: 3px;
            background: #b8fff5;
            box-shadow: 0 0 18px rgba(71, 249, 225, .80);
            pointer-events: none;
        }
        .handle {
            position: absolute;
            top: 50%;
            left: 50%;
            display: grid;
            place-items: center;
            width: 48px;
            height: 48px;
            transform: translate(-50%, -50%);
            border-radius: 50%;
            color: #074a56;
            background: #e9fffc;
            font-size: 23px;
            font-weight: 800;
            box-shadow: 0 0 30px rgba(41, 225, 209, .50);
        }
        .label {
            position: absolute;
            top: 18px;
            z-index: 4;
            max-width: 44%;
            padding: 9px 13px;
            border-radius: 10px;
            background: rgba(4, 20, 33, .86);
            border: 1px solid rgba(125, 238, 228, .25);
            color: #e8ffff;
            font-size: 12px;
            font-weight: 750;
            letter-spacing: .03em;
            pointer-events: none;
        }
        .label.left {
            left: 16px;
        }
        .label.right {
            right: 16px;
            text-align: right;
        }
        #slider {
            position: absolute;
            inset: 0;
            z-index: 6;
            width: 100%;
            height: 100%;
            margin: 0;
            opacity: 0;
            cursor: ew-resize;
        }
        #slider:focus-visible {
            opacity: .025;
        }
        .footer {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 15px 2px 4px;
            color: #b3d0d9;
            font-size: 13px;
        }
        button {
            padding: 10px 15px;
            border-radius: 12px;
            background: linear-gradient(110deg, #12394d, #0d2f44);
            border: 1px solid #3c9998;
            color: #eaffff;
            font-weight: 650;
            cursor: pointer;
        }
        button:hover {
            border-color: #82fff1;
        }
        .stage:fullscreen {
            height: 100vh;
            width: 100vw;
            border-radius: 0;
        }
        @media (max-width: 700px) {
            .stage {
                height: 400px;
            }
            .label {
                font-size: 10px;
                padding: 8px;
            }
            .footer {
                flex-wrap: wrap;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .photo {
                transition: none;
            }
        }
      </style>
    </head>

    <body>
      <div class="stage" id="stage">

        <img
            class="photo"
            src="data:image/jpeg;base64,__BEFORE__"
            alt="Saved image from __LEFT_LABEL__"
        >

        <img
            class="photo"
            id="after"
            src="data:image/jpeg;base64,__AFTER__"
            alt="Saved image from __RIGHT_LABEL__"
        >

        <div class="divider" id="divider">
            <div class="handle">↔</div>
        </div>

        <div class="label left">__LEFT_LABEL__</div>
        <div class="label right">__RIGHT_LABEL__</div>

        <input
            id="slider"
            type="range"
            min="0"
            max="100"
            value="50"
            aria-label="Drag or use arrow keys to compare the two images"
        >
      </div>

      <div class="footer">
        <span>Drag across the image • Arrow keys offer precise comparison</span>
        <button id="fullscreen" type="button">⛶ Fullscreen</button>
      </div>

      <script>
        const slider = document.getElementById('slider');
        const after = document.getElementById('after');
        const divider = document.getElementById('divider');
        const fullscreenButton = document.getElementById('fullscreen');

        function updateComparison() {
            const value = Number(slider.value);

            // Before stays visible on the LEFT.
            // After appears on the RIGHT of the divider.
            after.style.clipPath = `inset(0 0 0 ${value}%)`;
            divider.style.left = `${value}%`;
        }

        slider.addEventListener('input', updateComparison);
        updateComparison();

        fullscreenButton.addEventListener('click', async () => {
            const stage = document.getElementById('stage');

            try {
                if (!document.fullscreenElement && stage.requestFullscreen) {
                    await stage.requestFullscreen();
                } else if (document.fullscreenElement) {
                    await document.exitFullscreen();
                }
            } catch (error) {
                fullscreenButton.textContent = 'Fullscreen unavailable';
            }
        });
      </script>
    </body>
    </html>
    """

    replacements = {
        "__ZOOM__": f"{zoom:.2f}",
        "__BEFORE__": before,
        "__AFTER__": after,
        "__LEFT_LABEL__": escape(before_name),
        "__RIGHT_LABEL__": escape(after_name),
    }

    for placeholder, value in replacements.items():
        viewer = viewer.replace(placeholder, value)

    show_html(
        viewer,
        height=660,
        scrolling=False,
    )


# ==========================================================
# 5. STREAMLIT RESTORATION STUDIO
# ==========================================================

def render_studio() -> None:

    apply_premium_styles()
    render_header()

    datasets = {
        name: index_images(path)
        for name, path in FOLDERS.items()
    }

    missing = [
        name
        for name, images in datasets.items()
        if not images
    ]

    if missing:
        st.error(
            "Image folders missing or empty: "
            + ", ".join(missing)
        )

        st.code(
            "\n".join(
                f"{name}: {FOLDERS[name]}"
                for name in missing
            )
        )
        return

    matching_ids = set.intersection(
        *(
            set(items)
            for items in datasets.values()
        )
    )

    if not matching_ids:
        st.error(
            "No matching filename IDs found across all four methods."
        )
        return

    image_ids = sorted(
        matching_ids,
        key=natural_id_key,
    )

    if st.session_state.get("pro_studio_image") not in matching_ids:
        st.session_state["pro_studio_image"] = (
            "1003" if "1003" in matching_ids else image_ids[0]
        )

    st.caption(
        f"{len(image_ids)} matching image IDs across all four LSUI collections. "
        "This is a visual gallery, not the 108-pair quality benchmark."
    )

    # ------------------------------------------------------
    # IMAGE NAVIGATION
    # ------------------------------------------------------

    def move_image(change: int) -> None:
        current = st.session_state["pro_studio_image"]
        position = image_ids.index(current)

        st.session_state["pro_studio_image"] = image_ids[
            (position + change) % len(image_ids)
        ]

    previous, selector, next_image = st.columns(
        [1, 4, 1],
        gap="medium",
    )

    with previous:
        st.button(
            "◀ Previous",
            on_click=move_image,
            args=(-1,),
            use_container_width=True,
        )

    with selector:
        selected_id = st.selectbox(
            "Image ID",
            image_ids,
            key="pro_studio_image",
        )

    with next_image:
        st.button(
            "Next ▶",
            on_click=move_image,
            args=(1,),
            use_container_width=True,
        )

    # ------------------------------------------------------
    # MODEL COMPARISON OPTIONS
    # ------------------------------------------------------

    model_names = list(FOLDERS)

    left_col, right_col, zoom_col = st.columns(
        [2, 2, 1],
        gap="medium",
    )

    with left_col:
        before_name = st.selectbox(
            "Left / Before",
            model_names,
            index=0,
        )

    with right_col:
        after_name = st.selectbox(
            "Right / After",
            model_names,
            index=3,
        )

    with zoom_col:
        zoom = st.slider(
            "Zoom",
            1.0,
            2.5,
            1.0,
            0.1,
        )

    before_path = datasets[before_name][selected_id]
    after_path = datasets[after_name][selected_id]

    before_b64 = preview_b64(
        str(before_path),
        before_path.stat().st_mtime_ns,
    )

    after_b64 = preview_b64(
        str(after_path),
        after_path.stat().st_mtime_ns,
    )

    render_comparison(
        before_b64,
        after_b64,
        before_name,
        after_name,
        zoom,
    )

    st.caption(
        "The original image files are unchanged. Previews are resized and "
        "letterboxed for interactive display only; differing aspect ratios "
        "can limit pixel-perfect visual alignment. No PSNR/SSIM is computed "
        "from this viewer."
    )

    # ------------------------------------------------------
    # DOWNLOAD ORIGINAL SAVED IMAGES
    # ------------------------------------------------------

    download_left, download_right = st.columns(
        2,
        gap="medium",
    )

    with download_left:
        st.download_button(
            label=f"Download {before_name}",
            data=before_path.read_bytes(),
            file_name=before_path.name,
            mime=(
                mimetypes.guess_type(before_path.name)[0]
                or "application/octet-stream"
            ),
            use_container_width=True,
        )

    with download_right:
        st.download_button(
            label=f"Download {after_name}",
            data=after_path.read_bytes(),
            file_name=after_path.name,
            mime=(
                mimetypes.guess_type(after_path.name)[0]
                or "application/octet-stream"
            ),
            use_container_width=True,
        )


# ==========================================================
# 6. APPLICATION ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    st.set_page_config(
        page_title="Ocean Vision X Pro | Restoration Studio",
        page_icon="🌊",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    render_studio()
