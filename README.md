# FITS Browser

A lightweight Python/wxPython FITS preview and quality-inspection tool for astrophotography, especially for reviewing N.I.N.A. light frames before calibration and stacking. Developed for Windows.

**Current version: 8.4**

## Installation

Install Python 3 and the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Double-click `fits_browser.pyw` to launch without a console, or run:

```powershell
python fits_browser.pyw
```

An optional FITS filename or folder path can be supplied as an argument.

## Features

- Fast monochrome previews with automatic Siril-like display stretch, asynchronous loading, neighbouring-frame preloading and a small image cache.
- FITS support: `.fit`, `.fits`, `.fts` and their `.fz` variants.
- Sortable file, HFR and star-count columns; persistent per-folder selection state.
- Zoom and pan retained while navigating images.
- Optional automatic 180° preview rotation using `PIERSIDE`, relative to the first chronological exposure with a valid pier side. Recognizable timestamps in filenames are used when available for all files; otherwise the FITS `DATE-OBS` header is used. Original FITS pixel data are not changed.

## Reviewing a session

1. Open a folder containing FITS light frames.
2. Inspect each preview and uncheck frames to reject them. `Hidden` shows only unchecked files; `Skip unchecked` skips them during keyboard navigation.
3. In a folder named `LIGHT` or `LIGHTS`, `Send2Trash` moves unchecked files to the sibling folder `LIGHT_removed`. If a destination filename already exists, choose Yes to replace duplicates, No to skip them, or Cancel to stop the operation. No is the default. Files are not sent to the operating system recycle bin.

### Quality indicators

HFR and star counts are extracted from filenames matching the suffix `_<HFR>_<Stars>_<Index>.fit` (other supported FITS extensions also work), e.g. `target_2.80_950_001.fit`. Configure N.I.N.A. filename patterns accordingly. Missing values are excluded from the statistics.

The bottom status line displays the mean and population standard deviation for each metric. Only the unfavourable tail is flagged: high HFR or low star count. Orange denotes a deviation greater than 2 standard deviations (up to 3); red denotes a deviation greater than 3. These are visual indicators, not automatic rejection criteria. Statistics remain fixed until the folder is opened again, including after moving rejected files. Hover over the statistics to see the original flagged counts.

### Keyboard and mouse

| Control | Action |
| --- | --- |
| Up / Down | Previous / next frame |
| Page Up / Page Down | Navigate by ten frames |
| X / Space | Check or uncheck selected frame (configurable) |
| Mouse wheel | Zoom centred on pointer |
| Left drag | Pan |
| Double-click preview | Fit image to window |
| F11 / Esc | Enter or toggle fullscreen / exit fullscreen |

## Stored settings

Application preferences are saved in `config.json` under `%APPDATA%/FitsBrowser` on Windows. The `.fits_browser_state.json` file in each image folder stores unchecked filenames. Removing frames from the image folder is only performed by `Send2Trash` when invoked by the user.

## License

MIT. See [LICENSE](LICENSE).
