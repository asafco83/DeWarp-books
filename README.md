# DeWarp books

Straightens curved and warped book pages in a PDF: phone photos and scans where the lines bend near the spine. You check each page with a live before/after preview and a strength slider, then export a new, flat PDF.

It runs on your own computer. Nothing is uploaded.
<img width="1519" height="906" alt="image" src="https://github.com/user-attachments/assets/129310da-64bf-4c69-96cb-4f7eb7b5d82f" />


## Setup (once, Windows)

1. **Install Python** from <https://www.python.org/downloads/>.
   During setup, tick **"Add python.exe to PATH"**.

2. **Download this repo:** click the green **Code** button → **Download ZIP**, and unzip it into a folder (for example `C:\Users\<you>\Downloads\dewarp`).

3. **Install the libraries.** Open **Command Prompt** and run these two lines, one at a time:

   ```
   py -m pip install pymupdf pillow numpy onnxruntime
   py -m pip install --no-deps docuwarp
   ```

   Keep the `--no-deps`. It's needed because docuwarp asks for old library versions that don't install on current Python, and it works fine with the new ones.

   You can skip this step: `Dewarp.bat` installs whatever is missing the first time you run it.

4. **Optional: the second engine.** In ⚙ Options you can switch to **page-dewarp**. It fits a 3D sheet to the page instead of using AI. It's slower, ignores the strength slider, and was weaker on our test pages, so most people don't need it. To use it, run this once:

   ```
   py -m pip install page-dewarp
   ```

## Use

**Double-click `Dewarp.bat`.** Your browser opens. Pick a PDF from the folder, or drag a PDF onto `Dewarp.bat` to open it directly.

Keep the black window open while you work. Close it when you're done.

- **Pages:** use the page strip, ◀ ▶, or PageUp/PageDown.
- **Strength slider:** sets how much correction this page gets, and the preview updates as you drag. **Auto** picks the straightest result for the page. **Keep original** leaves the page untouched.
- **⚙ Options:**
  - **Margin:** raise it if text or pictures at the page edges get cut off.
  - **Engine** and **Render DPI**.
  - **Pages to export** and **Skip first N** pages.
  - **JPEG quality** or **Lossless**, the output file name, and before/after preview images.
- **Export PDF:** writes `<name>_dewarped.pdf` next to the original, at full resolution.

Your settings are saved in `<name>_dewarp.json`, so you can stop and continue later.

If Windows shows "Windows protected your PC" the first time, click **More info → Run anyway**.

## Command line (optional)

```
py dewarp_pdf.py book.pdf                      # whole book, automatic strength
py dewarp_pdf.py book.pdf --pages 1-20 --compare previews
py dewarp_pdf.py book.pdf --strength 0.6 --margin 0.12 --lossless
```

Run `py dewarp_pdf.py -h` for all options.

## Files

| File | What it is |
|---|---|
| `Dewarp.bat` | Double-click launcher (Windows) |
| `dewarp_gui.py` | The page-by-page tool with live preview (opens in your browser) |
| `dewarp_pdf.py` | The dewarping engine, also usable from the command line |
| `requirements.txt` | The libraries, for `pip install -r requirements.txt` (then install docuwarp with `--no-deps`, as above; page-dewarp is optional) |

The straightening uses the UVDoc neural network (through the `docuwarp` package), running on your computer's CPU.

## On macOS or Linux

Follow the same steps, but use `python3` instead of `py`, and start the tool with:

```
python3 dewarp_gui.py book.pdf
```
