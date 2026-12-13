#!/usr/bin/env python3
"""
dewarp_pdf.py: straighten curved / warped book pages in a PDF, page by page.

Takes a PDF of scanned or photographed book pages, flattens every page and writes
a new PDF you can load into the PDF-to-EPUB converter (turn its "Dewarp" option
off there, since the pages are already straight).

Engines
  docuwarp     (default) The UVDoc neural network. Best on phone photos with strong
               curvature near the spine or at an angle. Runs on an ordinary CPU,
               about 1 to 3 seconds a page. The model ships inside the package, so
               nothing is downloaded at run time.
  page-dewarp  The "cubic sheet" 3D page model. No AI, purely geometric.
  none         Only re-packs the pages (useful with --pages to cut a PDF).

Setup (once)
  Python 3.9 or newer. Then:
      pip install pymupdf pillow numpy onnxruntime
      pip install --no-deps docuwarp
  (--no-deps matters: docuwarp pins old versions of Pillow and onnxruntime that
   don't install on current Python. It works fine with the current ones.)
  Optional, for --engine page-dewarp:
      pip install page-dewarp

Usage
  python dewarp_pdf.py book.pdf
  python dewarp_pdf.py book.pdf -o book_flat.pdf
  python dewarp_pdf.py book.pdf --pages 1-20,35 --compare previews
  python dewarp_pdf.py book.pdf --engine page-dewarp

Options
  -o, --output     output PDF (default: <input>_dewarped.pdf)
  --engine         docuwarp | page-dewarp | none   (default: docuwarp)
  --pages          which pages, e.g. "1-10,15,20-" (default: all)
  --dpi            resolution to render pages that aren't a single scanned
                   image (default: 300). Scanned pages keep their own resolution.
  --skip-first N   leave the first N pages as they are (covers, title pages)
  --compare DIR    also save before/after JPEGs side by side into DIR, to check
  --quality        JPEG quality in the output PDF (default: 92)
  --lossless       store pages as PNG instead of JPEG: no quality loss at all,
                   larger file
Resolution: scanned pages keep the resolution of the scan itself; the model only
decides the shape on a reduced copy, and the straightening is done at full size.
  --margin         docuwarp only: border to keep around the page the model finds,
                   as a share of the page size (default 0.08). Raise it if text
                   or pictures at the edges get cut off; 0 = the model's own crop.
  --strength       docuwarp only: how much of the model's bend to apply, 0 to 1,
                   or "auto" (default) to pick per page the strength that makes
                   the text rows straightest. Use e.g. 0.6 if pages still come
                   out bent the other way.

A page the engine fails on is kept as it was, and listed at the end.
"""
import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    try:
        import fitz  # older PyMuPDF
    except ImportError:
        sys.exit("PyMuPDF is missing. Run:  pip install pymupdf pillow numpy onnxruntime")
from PIL import Image, ImageDraw


def parse_pages(spec, n):
    if not spec:
        return list(range(n))
    out = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a = int(a) if a else 1
            b = int(b) if b else n
            out.extend(range(a - 1, min(b, n)))
        else:
            out.append(int(part) - 1)
    return sorted({i for i in out if 0 <= i < n})


def page_image(doc, page, dpi):
    """The page as a PIL image: the embedded scan at its own resolution when the
    page is one full-page image, otherwise a render at `dpi`."""
    imgs = page.get_images(full=True)
    if len(imgs) == 1 and not page.get_text().strip():
        # a scanned page: use the photo itself, not the page around it (white padding confuses the model)
        xref = imgs[0][0]
        rects = page.get_image_rects(xref)
        if rects:
            try:
                pix = fitz.Pixmap(doc, xref)
                if pix.n - pix.alpha >= 4:  # CMYK and the like
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                im = Image.open(io.BytesIO(pix.tobytes("png")))
                return im.convert("RGB"), max(72, round(im.width / (rects[0].width / 72)))
            except Exception:
                pass
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples), dpi


class DocuwarpEngine:
    """UVDoc predicts a grid that maps the curved page onto a flat one. On some pages it
    overshoots (a hollow page comes out bulging). So the bend is split from the plain
    crop/perspective part of the grid and applied at a strength: 'auto' tries strengths
    from 0 to 1 and keeps the one whose text rows come out straightest."""
    name = "docuwarp"

    def __init__(self, strength="auto", margin=0.08):
        try:
            import numpy as np
            from docuwarp.unwarp import Unwarp
        except ImportError:
            sys.exit("docuwarp is missing. Run:\n  py -m pip install onnxruntime numpy pillow\n  py -m pip install --no-deps docuwarp")
        self.np = np
        self.u = Unwarp()
        self.strength = strength
        self.margin = float(margin)
        self.last = None

    def _unwarp(self, im, grid, margin=0.0):
        """Sample the page through the grid. margin > 0 widens the grid around its centre, so the
        model's tight page crop keeps a border; the photo is padded with paper colour so the
        extra border never samples outside it."""
        np = self.np
        W, H = im.size
        a = np.asarray(im, dtype=np.float32) / 255
        out_size = (W, H)
        if margin > 0:
            c = grid.reshape(1, 2, -1).mean(axis=2)[:, :, None, None]
            grid = c + (grid - c) * (1 + margin)
            P = int(np.ceil(margin * max(W, H))) + 2
            paper = np.median(a.reshape(-1, 3), axis=0)
            pad = np.empty((H + 2 * P, W + 2 * P, 3), np.float32)
            pad[:] = paper
            pad[P:P + H, P:P + W] = a
            gx = ((grid[:, 0] + 1) / 2 * W + P) / (W + 2 * P) * 2 - 1
            gy = ((grid[:, 1] + 1) / 2 * H + P) / (H + 2 * P) * 2 - 1
            grid = np.stack([gx, gy], axis=1)
            a = pad
            out_size = (round(W * (1 + margin)), round(H * (1 + margin)))
        out = self.u.bilinear_unwarping.run(None, {"warped_img": a.transpose(2, 0, 1)[None],
                                                    "point_positions": grid.astype(np.float32),
                                                    "img_size": np.array(out_size)})[0][0]
        return Image.fromarray((out.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8))

    def _flat(self, p):
        # the same crop and perspective as the model's grid, with the bend taken out
        np = self.np
        c = p[0]
        H, W = c.shape[1:]
        ty = np.linspace(0, 1, H)[:, None]
        tx = np.linspace(0, 1, W)[None, :]
        tl, tr = c[:, 0, 0][:, None, None], c[:, 0, -1][:, None, None]
        bl, br = c[:, -1, 0][:, None, None], c[:, -1, -1][:, None, None]
        return ((1 - ty) * (1 - tx) * tl + (1 - ty) * tx * tr + ty * (1 - tx) * bl + ty * tx * br)[None]

    def _score(self, im, n=6):
        # straight text rows line up across the page: the row profile of each vertical strip
        # should rise and fall together with the profile of the whole page
        np = self.np
        g = np.asarray(im.convert("L"), dtype=np.float32)
        h, w = g.shape
        g = g[int(h * .05):int(h * .95), int(w * .05):int(w * .95)]
        ink = (g < np.median(g) * 0.6).astype(np.float32)
        full = ink.sum(1)
        if full.std() == 0:
            return 0.0
        cs = []
        for i in range(n):
            p = ink[:, i * ink.shape[1] // n:(i + 1) * ink.shape[1] // n].sum(1)
            if p.std() > 0:
                cs.append(np.corrcoef(p, full)[0, 1])
        return float(np.mean(cs)) if cs else 0.0

    def predict(self, im):
        """Run the model once: the full grid and its bend-free version."""
        np = self.np
        im = im.convert("RGB")
        if im.height > 1200:  # the model looks at 488x712 anyway; a big scan would only cost memory
            im = im.resize((max(1, round(im.width * 1200 / im.height)), 1200))
        r, _, _ = self.u.prepare_input(im)
        p = self.u.session.run(None, {"input": r.astype(np.float16)})[0].astype(np.float32)
        return p, self._flat(p)

    def render(self, im, pred, s, margin=None):
        p, flat = pred
        m = self.margin if margin is None else margin
        return self._unwarp(im.convert("RGB"), flat + float(s) * (p - flat), m)

    def auto(self, im, pred):
        """Best strength for this page, or None when the original is already straightest."""
        np = self.np
        small = im.convert("RGB").resize((900, max(1, int(900 * im.height / im.width))))
        tries = [(self._score(self.render(small, pred, s, 0.0)), round(float(s), 2)) for s in np.arange(0, 1.01, 0.1)]
        best, s = max(tries)
        return None if self._score(small) >= best else s

    def run(self, im, strength=None):
        im = im.convert("RGB")
        pred = self.predict(im)
        s = self.strength if strength is None else strength
        if s == "keep":
            self.last = "kept as is"
            return im
        if s == "auto":
            s = self.auto(im, pred)
            if s is None:  # the model made it no straighter: keep the page as it was
                self.last = "unchanged"
                return im
        s = float(s)
        self.last = f"strength {s:.2f}"
        return self.render(im, pred, s)


class PageDewarpEngine:
    name = "page-dewarp"

    def __init__(self):
        exe = shutil.which("page-dewarp")
        if not exe:
            sys.exit("page-dewarp is missing. Run:  pip install page-dewarp")
        self.exe = exe

    def run(self, im):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "page.jpg")
            im.save(src, quality=95)
            r = subprocess.run([self.exe, "-nb", "1", src], cwd=d, capture_output=True, text=True)
            outs = [f for f in os.listdir(d) if f.endswith("_thresh.png")]
            if r.returncode != 0 or not outs:
                raise RuntimeError((r.stderr or r.stdout or "no output").strip().splitlines()[-1][:200])
            return Image.open(os.path.join(d, outs[0])).convert("RGB")


def encode_page(im, quality=92, lossless=False):
    """Bytes for one PDF page image. Grey pages are stored as greyscale (a third of the size,
    nothing lost); lossless stores PNG instead of JPEG."""
    im = im.convert("RGB")
    sm = im.resize((96, 96))
    r, g, b = sm.split()
    from PIL import ImageChops
    if max(ImageChops.difference(r, g).getextrema()[1], ImageChops.difference(g, b).getextrema()[1]) < 10:
        im = im.convert("L")
    buf = io.BytesIO()
    if lossless:
        im.save(buf, format="PNG", optimize=False, compress_level=6)
    else:
        im.save(buf, format="JPEG", quality=int(quality), subsampling=0)
    return buf.getvalue()


def side_by_side(a, b, path):
    h = 1400
    ims = []
    for im in (a, b):
        im = im.convert("RGB").resize((max(1, int(im.width * h / im.height)), h))
        d = ImageDraw.Draw(im, "RGBA")
        for y in range(30, h, 48):  # faint guide lines to judge straightness
            d.line([(0, y), (im.width, y)], fill=(255, 0, 0, 60))
        ims.append(im)
    out = Image.new("RGB", (ims[0].width + ims[1].width + 20, h), "#ddd")
    out.paste(ims[0], (0, 0))
    out.paste(ims[1], (ims[0].width + 20, 0))
    out.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser(description="Straighten warped book pages in a PDF.")
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--engine", choices=["docuwarp", "page-dewarp", "none"], default="docuwarp")
    ap.add_argument("--pages")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--skip-first", type=int, default=0)
    ap.add_argument("--compare")
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--lossless", action="store_true")
    ap.add_argument("--strength", default="auto")
    ap.add_argument("--margin", type=float, default=0.08)
    a = ap.parse_args()

    if not os.path.isfile(a.input):
        sys.exit(f"No such file: {a.input}")
    out_path = a.output or os.path.splitext(a.input)[0] + "_dewarped.pdf"
    if os.path.abspath(out_path) == os.path.abspath(a.input):
        sys.exit("The output would overwrite the input; choose another name with -o")

    src = fitz.open(a.input)
    pages = parse_pages(a.pages, len(src))
    if not pages:
        sys.exit("No pages selected")
    if a.strength != "auto":
        try:
            float(a.strength)
        except ValueError:
            sys.exit("--strength must be auto or a number such as 0.6")
    engine = DocuwarpEngine(a.strength, a.margin) if a.engine == "docuwarp" else PageDewarpEngine() if a.engine == "page-dewarp" else None
    if a.compare:
        os.makedirs(a.compare, exist_ok=True)

    out = fitz.open()
    failed = []
    t0 = time.time()
    for k, i in enumerate(pages, 1):
        page = src[i]
        im, dpi = page_image(src, page, a.dpi)
        res = im
        note = "kept"
        if engine and i >= a.skip_first:
            t = time.time()
            try:
                res = engine.run(im)
                note = f"{time.time() - t:.1f}s" + (f", {engine.last}" if getattr(engine, "last", None) else "")
            except Exception as e:
                failed.append((i + 1, str(e)))
                note = "FAILED, kept original"
        if a.compare and res is not im:
            side_by_side(im, res, os.path.join(a.compare, f"page_{i + 1:04d}.jpg"))
        data = encode_page(res, a.quality, a.lossless)
        w_pt, h_pt = res.width * 72 / dpi, res.height * 72 / dpi
        p = out.new_page(width=w_pt, height=h_pt)
        p.insert_image(p.rect, stream=data)
        print(f"[{k}/{len(pages)}] page {i + 1}: {note}", flush=True)

    out.save(out_path, deflate=True, garbage=3)
    print(f"\nSaved {out_path}  ({len(pages)} pages, {time.time() - t0:.0f}s)")
    if failed:
        print("Pages kept as they were because the engine failed:")
        for n, why in failed:
            print(f"  page {n}: {why}")
    if a.compare:
        print(f"Before/after previews: {a.compare}")


if __name__ == "__main__":
    main()
