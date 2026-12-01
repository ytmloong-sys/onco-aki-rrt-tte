"""
Step 12: Export verified 300-DPI publication figures to RGB LZW-compressed TIFF
format compliant with Springer / Intensive Care Medicine submission specifications.
"""
from PIL import Image
import config


FIGURE_MAP = [
    ("Figure1_STROBE_Flow_Transatlantic.png", "Figure_1.tif"),
    ("Figure2_Primary_Survival_and_Meta.png", "Figure_2.tif"),
    ("Figure3_HTE_Subgroups_and_MAKE30.png", "Figure_3.tif"),
    ("Figure4_Sensitivity_and_GOC_Forest.png", "Figure_4.tif"),
    ("eFigure1_Love_Plot_Transatlantic.png", "Supplementary_Figure_1.tif"),
    ("Graphical_Abstract_ICM.png", "Graphical_Abstract.tif"),
]


def main():
    tiff_dir = config.OUTPUT_DIR / "submission_icm" / "figures_tiff"
    tiff_dir.mkdir(parents=True, exist_ok=True)

    for src_name, dst_name in FIGURE_MAP:
        src = config.OUTPUT_DIR / src_name
        if not src.exists():
            print(f"[SKIP] Missing source figure: {src}")
            continue
        dst = tiff_dir / dst_name
        with Image.open(src) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                rgba = im.convert("RGBA")
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            else:
                rgb = im.convert("RGB")
            rgb.save(dst, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
        with Image.open(dst) as chk:
            print(
                f"[OK] {dst_name}: {chk.size[0]}x{chk.size[1]} px, "
                f"mode={chk.mode}, dpi={chk.info.get('dpi')}, "
                f"compression={chk.info.get('compression')}"
            )


if __name__ == "__main__":
    main()
