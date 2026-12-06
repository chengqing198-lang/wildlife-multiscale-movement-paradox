"""Preflight the delivered PDF/PNG pairs at their native print size."""

import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess

import pymupdf as fitz
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "figure_candidates"
RECEIPT = CANDIDATES / "FIGURES_PREFLIGHT_RECEIPT.json"
WIDTH_PT = 159.2 * 72 / 25.4
PADDING_PT = .12


def expected():
    for index, height in enumerate((106, 98, 88, 96), 1):
        for variant in "ABC":
            yield CANDIDATES / f"Fig{index}_variant_{variant}.pdf", height
    for name in ("FigS1_Fence_Hardening_and_Weather_Ablation",
                 "FigS2_Horizon_Correlations_and_Ruaha_Profiles"):
        yield ROOT / "figures" / (name + ".pdf"), 92


def blocked_strings(text):
    terms = ["anti"+"gravity", "co"+"dex", "gpt-6.2-"+"astra"]
    return any(term in text.casefold() for term in terms)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def poppler(*args):
    return subprocess.check_output(args, text=True, encoding="utf-8", errors="replace")


def audit_boxes(items, boundary):
    problems = {"overlaps": [], "clips": []}
    for label, box in items:
        if not boundary.contains(fitz.Rect(box)):
            problems["clips"].append({"text": label, "box": [round(v, 3) for v in box]})
    for (a, first), (b, second) in combinations(items, 2):
        intersection = [min(first[i+2], second[i+2])-max(first[i], second[i])
                        for i in (0, 1)]
        if all(v > -2*PADDING_PT for v in intersection):
            problems["overlaps"].append({"text": [a, b], "boxes": [
                [round(v, 3) for v in box] for box in (first, second)]})
    return problems


def check(path, height_mm):
    out = {"pdf": path.relative_to(ROOT).as_posix()}
    png = path.with_suffix(".png")
    with fitz.open(path) as doc:
        page = doc[0]
        bounds = page.rect
        # Use an unbounded extraction rectangle and disable media-box clipping.
        # Visible text outside the page might otherwise disappear from extraction.
        clip = fitz.INFINITE_RECT()
        flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_MEDIABOX_CLIP & ~fitz.TEXT_PRESERVE_IMAGES
        layout = page.get_text("dict", clip=clip, flags=flags)
        words = [(w[4], w[:4]) for w in page.get_text("words", clip=clip, flags=flags)]
        spans = [(s["text"], s["bbox"]) for block in layout["blocks"]
                 for line in block.get("lines", []) for s in line["spans"] if s["text"].strip()]
        # The paint trace retains distinct draw operations even when the layout
        # extractor merges two neighboring or exactly overprinted word instances.
        traces = [("".join(chr(c[0]) for c in run["chars"]), run["bbox"])
                  for run in page.get_texttrace() if run["chars"]]
        audits = {key: {"count": len(items), **audit_boxes(items, bounds)}
                  for key, items in [("words", words), ("spans", spans), ("painted_text", traces)]}
        fonts = []
        for entry in page.get_fonts(full=True):
            name, ext, _, data = doc.extract_font(entry[0])
            fonts.append({"name": name, "bytes_embedded": len(data),
                          "truetype": ext == "ttf" and data[:4] in (b"\x00\x01\x00\x00", b"true"),
                          "subset": bool(re.match(r"^[A-Z]{6}\+", name))})
        pdf_scan = [str(doc.metadata), path.read_bytes().decode("latin1"),
                    *(t for t, _ in traces)]
        for ref in range(1, doc.xref_length()):
            pdf_scan.append(doc.xref_object(ref))
            if doc.xref_is_stream(ref):
                pdf_scan.append(doc.xref_stream(ref).decode("latin1"))
        n_overlaps = sum(len(a["overlaps"]) for a in audits.values())
        n_clips = sum(len(a["clips"]) for a in audits.values())
        out.update(pages=len(doc), width_pt=bounds.width, height_pt=bounds.height,
                   expected_height_mm=height_mm, image_xobjects=len(page.get_images(full=True)),
                   inline_or_xobject_images=len(page.get_image_info()), fonts=fonts,
                   text_audits=audits, overlaps=n_overlaps, clips=n_clips)
        pdf_text_ok = not any(blocked_strings(s) for s in pdf_scan)
    info = poppler("pdfinfo", str(path))
    match = re.search(r"Page size:\s*([\d.]+) x ([\d.]+) pts", info)
    pop_size = [float(v) for v in match.groups()] if match else []
    pop_images = sum(bool(re.match(r"^\s*\d+\s+\d+\s+", line))
                     for line in poppler("pdfimages", "-list", str(path)).splitlines())
    with Image.open(png) as im:
        im.load()
        dpi = im.info.get("dpi", ())
        sizes = list(im.size)
        png_info = {"mode": im.mode, "dpi": dpi, "pixels": sizes, "format": im.format}
        white = im.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
        png_text_ok = not blocked_strings(str(im.info)) and not blocked_strings(
            png.read_bytes().decode("latin1"))
    expected_pt = height_mm * 72 / 25.4
    checks = {
        "one_page": out["pages"] == 1,
        "physical_size": abs(out["width_pt"]-WIDTH_PT) <= .4 and abs(out["height_pt"]-expected_pt) <= .4,
        "pdfinfo_size": len(pop_size) == 2 and abs(pop_size[0]-WIDTH_PT) <= .4 and abs(pop_size[1]-expected_pt) <= .4,
        "pure_vector": out["image_xobjects"] == out["inline_or_xobject_images"] == pop_images == 0,
        "embedded_subset_truetype": bool(fonts) and all(f["subset"] and f["truetype"] for f in fonts),
        "text_present": all(a["count"] > 0 for a in audits.values()),
        "no_overlaps": n_overlaps == 0, "no_clips": n_clips == 0,
        "rgb_png": png_info["mode"] == "RGB" and png_info["format"] == "PNG" and white,
        "png_dpi": len(dpi) == 2 and all(abs(v-600)<.02 for v in dpi),
        "png_size": all(abs(actual-mm/25.4*600) <= 1 for actual, mm in zip(sizes, [159.2, height_mm])),
        "clean_content": pdf_text_ok and png_text_ok,
    }
    out.update(pdfinfo_points=pop_size, pdfimages_count=pop_images, png=png_info,
               pdf_sha256=digest(path), png_sha256=digest(png), checks=checks, passed=all(checks.values()))
    return out


def main():
    files = []
    for path, height in expected():
        try:
            result = check(path, height)
        except (OSError, ValueError, RuntimeError, IndexError, subprocess.SubprocessError) as error:
            result = {"pdf": path.relative_to(ROOT).as_posix(), "passed": False,
                      "error": type(error).__name__}
        files.append(result)
        print(path.name, "PASS" if result["passed"] else "FAIL",
              "overlaps", result.get("overlaps"), "clips", result.get("clips"))
    sources = [Path(__file__), ROOT / "scripts/render_all_figures.py", CANDIDATES / "STYLE_PROVENANCE.md"]
    clean = all(p.is_file() and not blocked_strings(p.read_text(encoding="utf-8")) for p in sources)
    passed = clean and all(r["passed"] for r in files)
    report = {"passed": passed, "expected_pairs": len(files), "pairs_passed": sum(r["passed"] for r in files),
              "width_mm": 159.2, "width_tolerance_pt": .4, "per_edge_overlap_padding_pt": PADDING_PT,
              "matrix_exemptions": 0, "sources_clean": clean, "files": files}
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if blocked_strings(serialized):
        raise ValueError("Invalid receipt content")
    RECEIPT.write_text(serialized+"\n", encoding="utf-8")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
