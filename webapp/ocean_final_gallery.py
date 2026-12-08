from pathlib import Path
from math import ceil

import streamlit as st
from PIL import Image, ImageOps

EXTENSIONS = {".png", ".jpg", ".jpeg"}


def image_index(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return {}

    return {
        p.stem: p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    }


def make_preview(path):
    with Image.open(path) as source:
        image = source.convert("RGB")

    image = ImageOps.contain(image, (300, 240))

    canvas = Image.new("RGB", (320, 260), (13, 26, 40))
    x = (320 - image.width) // 2
    y = (260 - image.height) // 2
    canvas.paste(image, (x, y))

    return canvas


def render_final_comparison_gallery(root):
    root = Path(root)

    st.markdown("## Final Enhanced Image Comparison")
    st.caption(
        "Ocean Vision X | Original vs Water-Net vs "
        "U-Shape vs Tuned Guided Filtering"
    )

    dataset = st.radio(
        "Select dataset",
        ["400-image LSUI gallery", "108-image paired benchmark"],
        horizontal=True,
        key="final_gallery_dataset",
    )

    if dataset.startswith("400"):
        folders = {
            "Original": root / "data/lsui/original_split/LSUI/test",
            "Water-Net": root / "outputs/water_net_400",
            "U-Shape": root / "outputs/u_shape_400",
            "Tuned Guided": (
                root / "research_upgrade/final_outputs/"
                "water_net_guided_final_400"
            ),
        }
    else:
        folders = {
            "Original": (
                root / "external/U-shape_Transformer/test/input"
            ),
            "Ground Truth": (
                root / "external/U-shape_Transformer/test/GT"
            ),
            "Water-Net": (
                root / "outputs/benchmark_108/water_net"
            ),
            "U-Shape": (
                root / "outputs/benchmark_108/u_shape"
            ),
            "Tuned Guided": (
                root / "research_upgrade/experiments/"
                "water_r2_e001_s025_108"
            ),
        }

    images = {
        label: image_index(folder)
        for label, folder in folders.items()
    }

    missing_folders = [
        label for label, folder in folders.items()
        if not folder.is_dir()
    ]

    if missing_folders:
        st.error(
            "Missing image folders: " + ", ".join(missing_folders)
        )
        return

    common_ids = set.intersection(
        *(set(group.keys()) for group in images.values())
    )

    def sort_key(value):
        return (0, int(value)) if value.isdigit() else (1, value)

    ids = sorted(common_ids, key=sort_key)

    if not ids:
        st.warning("No matching image IDs were found.")
        return

    expected = 400 if dataset.startswith("400") else 108

    st.metric("Matching images available", len(ids))

    if len(ids) != expected:
        st.warning(
            f"Expected {expected} matching image IDs, "
            f"but found {len(ids)}. Check filename alignment."
        )

    choice = st.selectbox(
        "Find an image",
        ["Browse all images"] + ids,
        key="final_gallery_id",
    )

    if choice == "Browse all images":
        page_size = st.selectbox(
            "Images per page",
            [5, 10, 20],
            index=1,
            key="final_gallery_page_size",
        )

        total_pages = ceil(len(ids) / page_size)

        page = st.number_input(
            "Page number",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key="final_gallery_page",
        )

        start = (page - 1) * page_size
        visible_ids = ids[start:start + page_size]

        st.caption(
            f"Page {page} of {total_pages} | "
            f"Images {start + 1}–{start + len(visible_ids)}"
        )
    else:
        visible_ids = [choice]

    for image_id in visible_ids:
        st.markdown(f"#### Image {image_id}")

        cols = st.columns(len(images), gap="small")

        for col, (label, group) in zip(cols, images.items()):
            with col:
                st.image(
                    make_preview(group[image_id]),
                    caption=label,
                    use_container_width=True,
                )

        st.divider()

    st.caption(
        "Images are fitted into equal-size preview panels "
        "without changing their aspect ratios. "
        "The 400-image gallery is separate from the "
        "108-image quantitative benchmark."
    )
