# FITS Browser wxPython - Siril-like preview viewer
#
# Version history:
#   8.4 - Send2Trash: optional replacement of duplicate files.
#   8.3 - Statistics on counter line, outlier diagnostic tooltip,
#         explicit per-cell colour mask.
#   8.2 - UltimateListCtrl, one-sided HFR/Stars statistics, relative
#         PIERSIDE auto-rotation of previews.
#   8.1 - Fixed filename (fits_browser.pyw), version in both window titles,
#         and tooltips for all toolbar controls.
#   8.0 - Persistent toggle-key and skip-unchecked navigation preferences.
#   7.x - Added Space as an explicit keyboard shortcut alongside X.
#
# Double-click this .pyw file on Windows to run without a console.
#
# Optional startup argument: a FITS file or a folder.
# A FITS file opens its folder and selects that exact image.
#
# Dependencies:
#   pip install wxPython numpy astropy pillow
#
# Controls:
#   Up / Down        Previous / next FITS (see Skip unchecked)
#   X / Space        Check/uncheck selected FITS (configurable)
#   Mouse wheel      Zoom, centered on cursor
#   Left drag        Pan
#   Double-click     Fit image to window
#   F11              Toggle viewer fullscreen
#   Esc              Exit fullscreen
#
# Normal list:
#   - All FITS are always shown.
#   - Checked   = active
#   - Unchecked = hidden/rejected
#   - Up/Down skips unchecked rows only if Skip unchecked is enabled.
#
# "Show ONLY hidden":
#   - Shows only unchecked/hidden FITS.
#   - Up/Down navigates through them regardless of Skip unchecked.
#
# Toolbar preferences (saved in the application config):
#   - Toggle: X, Space, or X + Space.
#   - Skip unchecked: skip unchecked FITS during keyboard navigation.
#
# Send2Trash:
#   - Enabled when the current folder is named LIGHT or LIGHTS.
#   - Moves hidden FITS to the standard sibling folder LIGHT_removed.
#   - Overwrites existing files only after explicit confirmation.
#
# Hidden state is non-destructive and is stored in:
#   .fits_browser_state.json
# inside the current FITS folder.

import os
import sys
import re
import json
import math
import shutil
import threading
from pathlib import Path
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits
from PIL import Image

import wx
from wx.lib.agw import ultimatelistctrl as ulc


# ============================================================
# PARAMETERS
# ============================================================

STATS_PROXY_MAX = 512
DISPLAY_PROXY_MAX = 2200

SHADOWS_CLIP = -2.8
TARGET_BACKGROUND = 0.25

MAX_WORKERS = 2
CACHE_LIMIT = 6

# Maximum enlargement of the DISPLAY proxy itself.
# This prevents huge temporary bitmaps at extreme zoom.
MAX_RENDER_SCALE = 2.0

SUPPORTED_EXTENSIONS = (".fits", ".fit",
                        ".fts", ".fits.fz",
                        ".fit.fz", ".fts.fz",
                        )

STATE_FILENAME = ".fits_browser_state.json"

APP_NAME = "FitsBrowser"
APP_VERSION = "8.4"
APP_CONFIG_FILENAME = "config.json"

TOGGLE_KEY_MODES = ("X", "Space", "X + Space")
DEFAULT_TOGGLE_KEY_MODE = "X + Space"
DEFAULT_SKIP_UNCHECKED = True
DEFAULT_AUTO_ROTATE = True
WARNING_SIGMA = 2.0
ALERT_SIGMA = 3.0
WARNING_COLOR = "#D97706"
ALERT_COLOR = "#DC2626"

LIGHT_FOLDER_NAMES = {"light", "lights"}

RE_HFR_STARS = re.compile(
    r"_(?P<hfr>\d+(?:\.\d+)?)_(?P<stars>\d+)_\d+\.f(?:it|its|ts)(?:\.fz)?$",
    re.IGNORECASE,
)


# ============================================================
# PERSISTENT APP CONFIG
# ============================================================

def app_config_path() -> Path:
    base = os.environ.get("APPDATA")

    if base:
        folder = Path(base) / APP_NAME
    else:
        folder = Path.home() / f".{APP_NAME}"

    folder.mkdir(parents=True, exist_ok=True)
    return folder / APP_CONFIG_FILENAME


def load_app_config() -> dict:
    path = app_config_path()

    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass

    return {}


def save_app_config(config: dict) -> None:
    try:
        app_config_path().write_text(
            json.dumps(config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


# ============================================================
# PER-FOLDER STATE
# ============================================================

def folder_state_path(folder: str) -> Path:
    return Path(folder) / STATE_FILENAME


def load_folder_state(folder: str) -> dict:
    path = folder_state_path(folder)

    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            hidden = data.get("hidden", [])

            if isinstance(hidden, list):
                return {"hidden": set(str(x) for x in hidden)}

    except Exception:
        pass

    return {"hidden": set()}


def save_folder_state(folder: str, hidden_names: set[str]) -> None:
    data = {"hidden": sorted(hidden_names)}

    folder_state_path(folder).write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ============================================================
# FITS PROCESSING
# ============================================================

@dataclass
class PreviewResult:
    path: str
    image: Image.Image
    width: int
    height: int
    median: float
    mad: float
    c0: float
    m: float
    hfr: str = ""
    stars: str = ""
    pier_side: str = ""
    rotated_image: Image.Image | None = None


def first_image_hdu(hdul):
    for hdu in hdul:
        if getattr(hdu, "data", None) is not None:
            return hdu

    return None


def normalize_pier_side(value):
    value = str(value).strip().lower()
    if value in ("east", "piereast"):
        return "East"
    if value in ("west", "pierwest"):
        return "West"
    return ""


def observation_time(value):
    try:
        dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def filename_time(path):
    # NINA-style date/time, e.g. 2026-12-08_23-42-10.
    match = re.search(
        r"(?<!\d)(\d{4}-\d{2}-\d{2})[T_ ]"
        r"(\d{2})[-:](\d{2})[-:](\d{2})(?!\d)",
        os.path.basename(path),
    )
    if not match:
        return None
    date, hour, minute, second = match.groups()
    return observation_time(f"{date}T{hour}:{minute}:{second}")


def read_orientation_header(path):
    # Header only; never accesses .data, including for compressed FITS.
    with fits.open(path, memmap=False, lazy_load_hdus=True) as hdul:
        header = hdul[0].header
        side = normalize_pier_side(header.get("PIERSIDE", ""))
        date = observation_time(header.get("DATE-OBS", ""))
        if side and date is not None:
            return date, side
        for hdu in hdul[1:]:
            header = hdu.header
            if not side:
                side = normalize_pier_side(header.get("PIERSIDE", ""))
            if date is None:
                date = observation_time(header.get("DATE-OBS", ""))
            if side and date is not None:
                break
        return date, side


def reference_pier_side(paths):
    # Fast path: when every filename contains a timestamp, only read the
    # reference header (or the next one if its PIERSIDE is unavailable).
    dated = [(filename_time(path), path) for path in paths]
    if dated and all(date is not None for date, _ in dated):
        for _, path in sorted(dated):
            try:
                _, side = read_orientation_header(path)
            except Exception:
                continue
            if side:
                return side
        return ""

    # Otherwise use DATE-OBS to establish the chronological order.
    candidates = []
    for path in paths:
        try:
            date, side = read_orientation_header(path)
        except Exception:
            continue
        if side and date is not None:
            candidates.append((date, path, side))
    return min(candidates)[2] if candidates else ""


def load_fits_2d(path: str):
    # memmap=False is intentional because NINA FITS commonly use
    # BZERO/BSCALE and Astropy must apply that scaling.
    with fits.open(path, memmap=False) as hdul:
        hdu = first_image_hdu(hdul)

        if hdu is None or hdu.data is None:
            raise ValueError("El FITS no contiene datos de imagen.")

        side = normalize_pier_side(hdu.header.get("PIERSIDE", ""))
        if not side:
            side = normalize_pier_side(hdul[0].header.get("PIERSIDE", ""))
        data = np.asarray(hdu.data)

        while data.ndim > 2:
            data = data[0]

        if data.ndim != 2:
            raise ValueError(f"Dimensiones FITS no soportadas: {data.shape}")

        data = np.asarray(data, dtype=np.float32)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        return data, side


def normalize_sensor_range(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)

    mn = float(np.min(arr))
    mx = float(np.max(arr))

    if mn < 0:
        arr = arr - mn
        mx = float(np.max(arr))

    if mx <= 1.5:
        divisor = 1.0
    elif mx <= 255:
        divisor = 255.0
    elif mx <= 65535:
        divisor = 65535.0
    else:
        divisor = mx if mx > 0 else 1.0

    return np.clip(arr / divisor, 0.0, 1.0)


def mean_downsample(arr: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = arr.shape
    scale = max(1, math.ceil(max(h, w) / max_dim))

    if scale == 1:
        return np.asarray(arr, dtype=np.float32)

    h2 = (h // scale) * scale
    w2 = (w // scale) * scale

    if h2 <= 0 or w2 <= 0:
        return np.asarray(arr, dtype=np.float32)

    cropped = arr[:h2, :w2]

    reduced = cropped.reshape(h2 // scale, scale,
                              w2 // scale, scale,
                              ).mean(axis=(1, 3))

    return np.asarray(reduced, dtype=np.float32)


def mtf(x: np.ndarray, m: float) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)

    if m <= 0.0:
        return np.zeros_like(x)

    if m >= 1.0:
        return x

    with np.errstate(divide="ignore", invalid="ignore"):
        y = ((m - 1.0) * x) / (((2.0 * m - 1.0) * x) - m)

    y = np.where(x <= 0.0, 0.0, y)
    y = np.where(x >= 1.0, 1.0, y)

    y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0)

    return np.clip(y, 0.0, 1.0)


def find_midtones_balance(x: float, target_background: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    t = max(1e-6, min(1.0 - 1e-6, float(target_background)))

    if x <= 0.0:
        return 0.0

    if x >= 1.0:
        return 1.0

    denom = x + t - 2.0 * x * t

    if abs(denom) < 1e-12:
        return 0.5

    m = x * (1.0 - t) / denom
    return max(0.0, min(1.0, m))


def compute_stf_params(img_small_norm: np.ndarray):
    med = float(np.median(img_small_norm))
    mad = float(np.median(np.abs(img_small_norm - med)))

    c0 = med + SHADOWS_CLIP * mad
    c0 = max(0.0, min(0.999999, c0))
    c1 = 1.0

    denom = max(1e-12, c1 - c0)

    x = (med - c0) / denom
    x = max(0.0, min(1.0, x))

    m = find_midtones_balance(x, TARGET_BACKGROUND)

    return med, mad, c0, c1, m


def apply_stf(img_norm: np.ndarray, c0: float,
              c1: float, m: float,
              ) -> np.ndarray:
    denom = max(1e-12, c1 - c0)

    x = np.clip((img_norm - c0) / denom, 0.0, 1.0)

    return mtf(x, m)


def parse_name_info(path: str):
    match = RE_HFR_STARS.search(os.path.basename(path))

    if match:
        return match.group("hfr"), match.group("stars")

    return "", ""


def make_preview(path: str) -> PreviewResult:
    data, pier_side = load_fits_2d(path)

    stats_proxy = mean_downsample(data, STATS_PROXY_MAX)

    stats_norm = normalize_sensor_range(stats_proxy)

    med, mad, c0, c1, m = compute_stf_params(stats_norm)

    display_proxy = mean_downsample(data, DISPLAY_PROXY_MAX)

    display_norm = normalize_sensor_range(display_proxy)

    stretched = apply_stf(display_norm, c0, c1, m)

    arr8 = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)

    image = Image.fromarray(arr8, mode="L")

    hfr, stars = parse_name_info(path)

    return PreviewResult(path=path, image=image,
                         width=image.width, height=image.height,
                         median=med, mad=mad,
                         c0=c0, m=m,
                         hfr=hfr, stars=stars, pier_side=pier_side,
                         )


def quality_statistics(paths):
    hfr_values, star_values = [], []
    for path in paths:
        hfr, stars = parse_name_info(path)
        if hfr:
            hfr_values.append(float(hfr))
        if stars:
            star_values.append(int(stars))

    def summarize(values):
        if not values:
            return None
        return float(np.mean(values)), float(np.std(values, ddof=0))

    return summarize(hfr_values), summarize(star_values)


def quality_color(raw, stats, direction):
    if not raw or stats is None:
        return None
    mean, sigma = stats
    if sigma <= 0:
        return None
    z = direction * (float(raw) - mean) / sigma
    if z > ALERT_SIGMA:
        return ALERT_COLOR
    if z > WARNING_SIGMA:
        return WARNING_COLOR
    return None


def oriented_preview(result, enabled, reference):
    if not (enabled and reference and result.pier_side
            and result.pier_side != reference):
        return result
    # Preserve the original preview in cache; keep a rotated variant too.
    if result.rotated_image is None:
        result.rotated_image = result.image.transpose(Image.Transpose.ROTATE_180)
    return replace(result, image=result.rotated_image)


# ============================================================
# ASYNC PREVIEW MANAGER
# ============================================================

class PreviewManager:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        self.cache = {}
        self.cache_order = []
        self.pending = {}
        self.lock = threading.Lock()

    def get(self, path):
        with self.lock:
            result = self.cache.get(path)

            if result is not None:
                self._touch_locked(path)

            return result

    def request(self, path, callback=None):
        with self.lock:
            if path in self.cache:
                result = self.cache[path]
                self._touch_locked(path)

                if callback:
                    wx.CallAfter(callback, result)

                return

            # A preload may already be working on this FITS.
            # Attach the real viewer callback to that same Future.
            if path in self.pending:
                future = self.pending[path]

                if callback:
                    def deliver_existing(fut):
                        try:
                            result = fut.result()
                        except Exception as err:
                            wx.CallAfter(callback, err)
                        else:
                            wx.CallAfter(callback, result)

                    future.add_done_callback(deliver_existing)

                return

            future = self.executor.submit(make_preview, path)
            self.pending[path] = future

        def done(fut):
            try:
                result = fut.result()

                with self.lock:
                    self.pending.pop(path, None)
                    self.cache[path] = result
                    self._touch_locked(path)
                    self._trim_locked()

                if callback:
                    wx.CallAfter(callback, result)

            except Exception as err:
                with self.lock:
                    self.pending.pop(path, None)

                if callback:
                    wx.CallAfter(callback, err)

        future.add_done_callback(done)

    def _touch_locked(self, path):
        if path in self.cache_order:
            self.cache_order.remove(path)

        self.cache_order.append(path)

    def _trim_locked(self):
        while len(self.cache_order) > CACHE_LIMIT:
            old = self.cache_order.pop(0)
            self.cache.pop(old, None)

    def shutdown(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


# ============================================================
# VIEWER PANEL
# ============================================================

class ViewerPanel(wx.Panel):
    ZOOM_STEP = 1.20
    MIN_ZOOM_RATIO = 0.10
    MAX_ZOOM_RATIO = 12.0

    def __init__(self, parent):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.base_image = None
        self.current_path = None
        self.fit_scale = 1.0
        self.zoom_scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.dragging = False
        self.drag_last_x = 0
        self.drag_last_y = 0
        self.loading_text = ""

        # Persistent view state. It survives a cache miss / loading screen.
        self.has_view_state = False
        self.saved_zoom_ratio = 1.0
        self.saved_centre_frac_x = 0.5
        self.saved_centre_frac_y = 0.5
        self.bitmap_cache = None
        self.bitmap_cache_scale = None
        self.bitmap_cache_source_id = None
        self.Bind(wx.EVT_PAINT, self.on_paint)
        self.Bind(wx.EVT_SIZE, self.on_size)
        self.Bind(wx.EVT_MOUSEWHEEL, self.on_mousewheel)
        self.Bind(wx.EVT_LEFT_DOWN, self.on_left_down)
        self.Bind(wx.EVT_LEFT_UP, self.on_left_up)
        self.Bind(wx.EVT_MOTION, self.on_motion)
        self.Bind(wx.EVT_LEFT_DCLICK, self.on_double_click)

    # --------------------------------------------------------
    # View state
    # --------------------------------------------------------

    def _client_wh(self):
        size = self.GetClientSize()
        return max(10, size.width), max(10, size.height)

    def _calculate_fit_scale(self):
        if self.base_image is None:
            return 1.0

        cw, ch = self._client_wh()

        return min(cw / self.base_image.width, ch / self.base_image.height)

    def capture_view_state(self):
        if self.base_image is None:
            return

        cw, ch = self._client_wh()
        fit = self.fit_scale if self.fit_scale > 0 else 1.0
        zoom = self.zoom_scale if self.zoom_scale > 0 else fit
        self.saved_zoom_ratio = zoom / fit
        centre_img_x = ((cw / 2.0 - self.offset_x) / max(zoom, 1e-12))
        centre_img_y = ((ch / 2.0 - self.offset_y) / max(zoom, 1e-12))
        self.saved_centre_frac_x = (
            centre_img_x / max(1, self.base_image.width)
        )
        self.saved_centre_frac_y = (
            centre_img_y / max(1, self.base_image.height)
        )
        self.has_view_state = True

    def store_view_state(self):
        self.capture_view_state()

    def invalidate_bitmap(self):
        self.bitmap_cache = None
        self.bitmap_cache_scale = None
        self.bitmap_cache_source_id = None

    # --------------------------------------------------------
    # Public image operations
    # --------------------------------------------------------

    def show_loading(self, path):
        self.capture_view_state()
        self.current_path = path
        self.base_image = None
        self.loading_text = ("Cargando...\n" + os.path.basename(path))
        self.invalidate_bitmap()
        self.Refresh(False)

    def set_result(self, result: PreviewResult):
        # For a cache hit, the old image may still be present.
        # Capture the latest pan/zoom before replacing it.
        self.capture_view_state()
        self.current_path = result.path
        self.base_image = result.image
        self.loading_text = ""
        self.fit_scale = self._calculate_fit_scale()

        if self.has_view_state:
            self.zoom_scale = (self.fit_scale * self.saved_zoom_ratio)
            self.zoom_scale = min(self.zoom_scale, MAX_RENDER_SCALE)
            cw, ch = self._client_wh()
            centre_img_x = (self.saved_centre_frac_x * self.base_image.width)
            centre_img_y = (self.saved_centre_frac_y * self.base_image.height)
            self.offset_x = (cw / 2.0 - centre_img_x * self.zoom_scale)
            self.offset_y = (ch / 2.0 - centre_img_y * self.zoom_scale)
            self.invalidate_bitmap()
            self.Refresh(False)
            self.store_view_state()

        else:
            self.fit_to_window()

    def show_error(self, path, err):
        self.capture_view_state()
        self.current_path = path
        self.base_image = None
        self.loading_text = ("Error cargando:\n"
                             f"{os.path.basename(path)}\n\n"
                             f"{err}"
                             )

        self.invalidate_bitmap()
        self.Refresh(False)

    def fit_to_window(self):
        if self.base_image is None:
            return

        self.fit_scale = self._calculate_fit_scale()
        self.zoom_scale = self.fit_scale
        cw, ch = self._client_wh()
        rendered_w = (self.base_image.width * self.zoom_scale)
        rendered_h = (self.base_image.height * self.zoom_scale)
        self.offset_x = (cw - rendered_w) / 2.0
        self.offset_y = (ch - rendered_h) / 2.0
        self.invalidate_bitmap()
        self.Refresh(False)
        self.store_view_state()

    # --------------------------------------------------------
    # Bitmap rendering
    # --------------------------------------------------------

    def ensure_bitmap(self):
        if self.base_image is None:
            return None

        source_id = id(self.base_image)

        if (self.bitmap_cache is not None
            and self.bitmap_cache_source_id == source_id
            and self.bitmap_cache_scale is not None
            and abs(self.bitmap_cache_scale - self.zoom_scale) < 1e-9
            ):
            return self.bitmap_cache

        rw = max(1, int(round(self.base_image.width * self.zoom_scale)))
        rh = max(1, int(round(self.base_image.height * self.zoom_scale)))

        if (rw == self.base_image.width and rh == self.base_image.height):
            rendered = self.base_image
        else:
            resample = (Image.Resampling.LANCZOS if self.zoom_scale < 1.0
                        else Image.Resampling.BICUBIC
                        )

            rendered = self.base_image.resize((rw, rh), resample=resample)

        rgb = rendered.convert("RGB")
        wx_image = wx.Image(rgb.width, rgb.height)
        wx_image.SetData(rgb.tobytes())
        self.bitmap_cache = wx.Bitmap(wx_image)
        self.bitmap_cache_scale = self.zoom_scale
        self.bitmap_cache_source_id = source_id

        return self.bitmap_cache

    def on_paint(self, _event):
        dc = wx.AutoBufferedPaintDC(self)
        dc.SetBackground(wx.Brush(wx.BLACK))
        dc.Clear()

        if self.base_image is None:
            if self.loading_text:
                dc.SetTextForeground(wx.WHITE)
                lines = self.loading_text.splitlines()
                total_h = 0
                sizes = []

                for line in lines:
                    tw, th = dc.GetTextExtent(line)
                    sizes.append((tw, th))
                    total_h += th

                total_h += max(0, (len(lines) - 1) * 4)
                cw, ch = self._client_wh()
                y = (ch - total_h) // 2

                for line, (tw, th) in zip(lines, sizes):
                    x = (cw - tw) // 2
                    dc.DrawText(line, x, y)
                    y += th + 4

            return

        bitmap = self.ensure_bitmap()

        if bitmap is None:
            return

        dc.DrawBitmap(bitmap, int(round(self.offset_x)),
                      int(round(self.offset_y)), True,
                      )

    # --------------------------------------------------------
    # Mouse / resize
    # --------------------------------------------------------

    def on_size(self, event):
        if self.base_image is not None:
            # Preserve relative zoom and image centre across a window resize.
            self.capture_view_state()
            self.fit_scale = self._calculate_fit_scale()
            self.zoom_scale = min(
                self.fit_scale * self.saved_zoom_ratio, MAX_RENDER_SCALE,
            )
            cw, ch = self._client_wh()
            centre_img_x = (self.saved_centre_frac_x * self.base_image.width)
            centre_img_y = (self.saved_centre_frac_y * self.base_image.height)
            self.offset_x = (cw / 2.0 - centre_img_x * self.zoom_scale)
            self.offset_y = (ch / 2.0 - centre_img_y * self.zoom_scale)
            self.invalidate_bitmap()
            self.store_view_state()

        self.Refresh(False)
        event.Skip()

    def on_mousewheel(self, event):
        if self.base_image is None:
            return

        direction = (1 if event.GetWheelRotation() > 0 else -1)
        pos = event.GetPosition()
        self.zoom_at(pos.x, pos.y, direction)

    def zoom_at(self, x, y, direction):
        if self.base_image is None:
            return

        old_scale = self.zoom_scale
        factor = (self.ZOOM_STEP if direction > 0 else 1.0 / self.ZOOM_STEP)
        new_scale = old_scale * factor
        minimum = (self.fit_scale * self.MIN_ZOOM_RATIO)
        maximum = min(self.fit_scale * self.MAX_ZOOM_RATIO, MAX_RENDER_SCALE)
        new_scale = max(minimum, min(maximum, new_scale))

        if abs(new_scale - old_scale) < 1e-12:
            return

        image_x = (x - self.offset_x) / old_scale
        image_y = (y - self.offset_y) / old_scale
        self.zoom_scale = new_scale
        self.offset_x = (x - image_x * new_scale)
        self.offset_y = (y - image_y * new_scale)
        self.invalidate_bitmap()
        self.Refresh(False)
        self.store_view_state()

    def on_left_down(self, event):
        if self.base_image is None:
            return

        self.dragging = True
        pos = event.GetPosition()
        self.drag_last_x = pos.x
        self.drag_last_y = pos.y
        self.CaptureMouse()
        self.SetCursor(wx.Cursor(wx.CURSOR_SIZING))

    def on_motion(self, event):
        if (
            not self.dragging or not event.Dragging() or not event.LeftIsDown()
        ):
            return

        pos = event.GetPosition()
        dx = pos.x - self.drag_last_x
        dy = pos.y - self.drag_last_y
        self.offset_x += dx
        self.offset_y += dy
        self.drag_last_x = pos.x
        self.drag_last_y = pos.y

        # No rescaling here: panning only redraws the existing bitmap.
        self.Refresh(False)
        self.store_view_state()

    def on_left_up(self, _event):
        if not self.dragging:
            return

        self.dragging = False

        if self.HasCapture():
            self.ReleaseMouse()

        self.SetCursor(wx.Cursor(wx.CURSOR_ARROW))

    def on_double_click(self, _event):
        self.fit_to_window()


# ============================================================
# VIEWER FRAME
# ============================================================

class ViewerFrame(wx.Frame):
    def __init__(self, parent, app_controller):
        super().__init__(parent, title=f"FITS Viewer v{APP_VERSION}", size=(1200, 850))
        self.app_controller = app_controller
        self.fullscreen = False
        panel = wx.Panel(self)
        sizer = wx.BoxSizer(wx.VERTICAL)
        self.viewer = ViewerPanel(panel)
        self.status = wx.StaticText(panel, label="")
        sizer.Add(self.viewer, 1, wx.EXPAND)
        sizer.Add(
            self.status, 0,
            wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 5,
        )
        panel.SetSizer(sizer)
        self.Bind(wx.EVT_CHAR_HOOK, self.on_char_hook)
        self.Bind(wx.EVT_CLOSE, self.on_close)

    def on_char_hook(self, event):
        if self.app_controller.handle_key(event):
            return

        event.Skip()

    def on_close(self, event):
        # Closing the viewer only hides it. Double-clicking a file
        # in the browser brings it back.
        if event.CanVeto():
            event.Veto()
            self.Hide()
        else:
            event.Skip()

    def bring_front(self):
        if not self.IsShown():
            self.Show()

        self.Raise()
        self.SetFocus()

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self.ShowFullScreen(self.fullscreen)

    def exit_fullscreen(self):
        if self.fullscreen:
            self.fullscreen = False
            self.ShowFullScreen(False)

    def show_loading(self, path, position_text):
        self.viewer.show_loading(path)
        self.status.SetLabel(
            f"{position_text}    "
            f"{os.path.basename(path)}"
        )

    def show_result(self, result: PreviewResult, position_text: str):
        self.viewer.set_result(result)
        self.status.SetLabel(
            f"{position_text}    "
            f"{os.path.basename(result.path)}    "
            f"HFR={result.hfr or '-'}    "
            f"Stars={result.stars or '-'}" +
            (f"    PIERSIDE={result.pier_side}" if result.pier_side else "") +
            ("    Rotated 180°" if result.rotated_image is result.image else "")
        )

    def show_error(self, path, err, position_text):
        self.viewer.show_error(path, err)
        self.status.SetLabel(f"{position_text}    " f"Error: {err}")


# ============================================================
# BROWSER FRAME
# ============================================================

class BrowserFrame(wx.Frame):
    COL_USE = 0
    COL_NAME = 1
    COL_HFR = 2
    COL_STARS = 3

    def __init__(self, startup_path=None):
        super().__init__(None, title=f"FITS Browser v{APP_VERSION}", size=(850, 900))
        self.config = load_app_config()
        self.toggle_key_mode = self.config.get(
            "toggle_key_mode", DEFAULT_TOGGLE_KEY_MODE,
        )
        if self.toggle_key_mode not in TOGGLE_KEY_MODES:
            self.toggle_key_mode = DEFAULT_TOGGLE_KEY_MODE
        self.skip_unchecked = self.config.get(
            "skip_unchecked", DEFAULT_SKIP_UNCHECKED,
        )
        if not isinstance(self.skip_unchecked, bool):
            self.skip_unchecked = DEFAULT_SKIP_UNCHECKED
        self.auto_rotate = self.config.get("auto_rotate", DEFAULT_AUTO_ROTATE)
        if not isinstance(self.auto_rotate, bool):
            self.auto_rotate = DEFAULT_AUTO_ROTATE
        self.reference_side = ""
        self.reference_initialized = False
        self.hfr_stats = None
        self.star_stats = None
        self.folder = None
        self.all_files = []
        self.display_files = []
        self.hidden_names = set()
        self.current_path = None
        self.sort_column = self.COL_NAME
        self.sort_reverse = False
        self.rebuilding_list = False
        self.preview_manager = PreviewManager()
        self.build_ui()
        self.viewer_frame = ViewerFrame(self, self)
        self.viewer_frame.Show()
        self.Bind(wx.EVT_CHAR_HOOK, self.on_char_hook)
        self.Bind(wx.EVT_CLOSE, self.on_close)

        if startup_path is not None:
            path = os.path.abspath(startup_path)
            if os.path.isdir(path):
                self.open_folder_path(path)
                return
            if (os.path.isfile(path)
                    and path.lower().endswith(SUPPORTED_EXTENSIONS)):
                self.open_folder_path(os.path.dirname(path), initial_file=path)
                return
            wx.MessageBox(
                f"Ruta FITS no valida:\n\n{path}",
                "FITS Browser", wx.OK | wx.ICON_ERROR, self,
            )
            return

        last_dir = self.config.get("last_directory")

        if (last_dir and os.path.isdir(last_dir)):
            self.open_folder_path(last_dir)

    # --------------------------------------------------------
    # UI
    # --------------------------------------------------------

    def build_ui(self):
        panel = wx.Panel(self)
        outer = wx.BoxSizer(wx.VERTICAL)
        toolbar = wx.BoxSizer(wx.HORIZONTAL)
        self.open_button = wx.Button(panel, label="Open folder")
        self.open_button.SetToolTip("Open a folder containing FITS images.")
        self.only_hidden_cb = wx.CheckBox(panel, label="Hidden")
        self.only_hidden_cb.SetToolTip(
            "Show only unchecked (rejected) FITS. Uncheck to show all FITS. "
            "Does not change their selection state."
        )

        # Three-state master checkbox:
        #   checked      = all selected
        #   unchecked    = all hidden
        #   undetermined = mixed selection
        self.all_cb = wx.CheckBox(panel, label="All", style=wx.CHK_3STATE)
        self.all_cb.SetToolTip(
            "Check or uncheck all FITS in the folder, including those not "
            "currently visible. A mixed state means some FITS are unchecked."
        )
        self.trash_button = wx.Button(panel, label="Send2Trash")
        self.trash_button.SetToolTip(
            "Move unchecked FITS from LIGHT/LIGHTS to the sibling folder "
            "LIGHT_removed. Existing files are replaced only after confirmation."
        )
        toolbar.Add(self.open_button, 0, wx.RIGHT, 6)
        toolbar.Add(
            self.only_hidden_cb, 0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12,
        )
        toolbar.Add(self.all_cb, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
        toolbar.Add(self.trash_button, 0, wx.ALIGN_CENTER_VERTICAL)

        # Persistent program preferences, at the right of the toolbar.
        toolbar.AddStretchSpacer(1)
        toggle_label = wx.StaticText(panel, label="Toggle:")
        self.toggle_key_choice = wx.Choice(panel, choices=list(TOGGLE_KEY_MODES))
        self.toggle_key_choice.SetStringSelection(self.toggle_key_mode)
        self.toggle_key_choice.SetToolTip(
            "Choose X, Space, or both to check/uncheck the highlighted FITS. "
            "This preference is saved automatically."
        )
        self.skip_unchecked_cb = wx.CheckBox(panel, label="Skip unchecked")
        self.skip_unchecked_cb.SetValue(self.skip_unchecked)
        self.skip_unchecked_cb.SetToolTip(
            "When checked, Up/Down and Page Up/Down skip unchecked FITS. "
            "When unchecked, navigate through all FITS. Hidden view is unaffected. "
            "This preference is saved automatically."
        )
        toolbar.Add(toggle_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        toolbar.Add(self.toggle_key_choice, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
        toolbar.Add(self.skip_unchecked_cb, 0, wx.ALIGN_CENTER_VERTICAL)
        outer.Add(toolbar, 0, wx.EXPAND | wx.ALL, 6)
        self.path_label = wx.StaticText(panel, label="")
        path_row = wx.BoxSizer(wx.HORIZONTAL)
        path_row.Add(self.path_label, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        self.auto_rotate_cb = wx.CheckBox(panel, label="Auto-rotate")
        self.auto_rotate_cb.SetValue(self.auto_rotate)
        self.auto_rotate_cb.SetToolTip(
            "Rotate previews by 180 degrees if PIERSIDE differs from "
            "the first chronological exposure with a valid PIERSIDE. "
            "This preference is saved automatically. FITS are not modified."
        )
        path_row.Add(self.auto_rotate_cb, 0, wx.ALIGN_CENTER_VERTICAL)
        outer.Add(path_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        self.list = ulc.UltimateListCtrl(
            panel, style=wx.BORDER_SUNKEN,
            agwStyle=(ulc.ULC_REPORT | ulc.ULC_SINGLE_SEL
                      | ulc.ULC_BORDER_SELECT | ulc.ULC_SHOW_TOOLTIPS),
        )
        self.list.InsertColumn(self.COL_USE, "Use", width=52)
        self.list.InsertColumn(self.COL_NAME, "File", width=540)
        self.list.InsertColumn(self.COL_HFR, "HFR", width=70)
        self.list.InsertColumn(self.COL_STARS, "Stars", width=75)
        outer.Add(self.list, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 6)
        self.help_label = wx.StaticText(panel, label="")
        self.update_keyboard_help()
        outer.Add(
            self.help_label, 0,
            wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 6,
        )
        self.counter_label = wx.StaticText(
            panel, label="Selected: 0    Hidden: 0    Trashed: 0",
        )
        counter_row = wx.BoxSizer(wx.HORIZONTAL)
        counter_row.Add(self.counter_label, 0, wx.ALIGN_CENTER_VERTICAL)
        counter_row.AddStretchSpacer(1)
        self.stats_label = wx.StaticText(panel, label="HFR: —    |    Stars: —")
        counter_row.Add(self.stats_label, 0, wx.ALIGN_CENTER_VERTICAL)
        outer.Add(counter_row, 0, wx.EXPAND | wx.ALL, 6)
        self.update_stats_label()
        panel.SetSizer(outer)
        self.open_button.Bind(wx.EVT_BUTTON, self.on_open_folder)
        self.only_hidden_cb.Bind(wx.EVT_CHECKBOX, self.on_only_hidden)
        self.all_cb.Bind(wx.EVT_CHECKBOX, self.on_all_checkbox)
        self.trash_button.Bind(wx.EVT_BUTTON, self.on_send_to_trash)
        self.toggle_key_choice.Bind(wx.EVT_CHOICE, self.on_navigation_settings)
        self.skip_unchecked_cb.Bind(wx.EVT_CHECKBOX, self.on_navigation_settings)
        self.auto_rotate_cb.Bind(wx.EVT_CHECKBOX, self.on_auto_rotate)
        self.list.Bind(ulc.EVT_LIST_ITEM_SELECTED, self.on_list_selected)
        self.list.Bind(ulc.EVT_LIST_ITEM_ACTIVATED, self.on_list_activated)
        self.list.Bind(ulc.EVT_LIST_COL_CLICK, self.on_column_click)
        self.list.Bind(ulc.EVT_LIST_ITEM_CHECKED, self.on_item_check_changed)
        self.update_trash_button()
        self.update_counters()

    # --------------------------------------------------------
    # Keyboard
    # --------------------------------------------------------

    def on_char_hook(self, event):
        if self.handle_key(event):
            return

        event.Skip()

    def update_keyboard_help(self):
        self.help_label.SetLabel(
            "↑/↓ navegar    "
            f"{self.toggle_key_mode} check/uncheck    "
            "rueda zoom    arrastrar pan    "
            "doble clic imagen = Fit    "
            "F11 fullscreen"
        )

    def on_navigation_settings(self, _event):
        old_skip = self.skip_unchecked
        self.toggle_key_mode = self.toggle_key_choice.GetStringSelection()
        self.skip_unchecked = self.skip_unchecked_cb.GetValue()
        self.config["toggle_key_mode"] = self.toggle_key_mode
        self.config["skip_unchecked"] = self.skip_unchecked
        save_app_config(self.config)
        self.update_keyboard_help()
        if old_skip != self.skip_unchecked:
            self.preload_neighbors()
        # Resume image navigation immediately after changing a preference.
        wx.CallAfter(self.list.SetFocus)

    def handle_key(self, event):
        key = event.GetKeyCode()
        focus = wx.Window.FindFocus()

        # Let the preference controls handle their own keyboard interaction.
        if focus == self.toggle_key_choice:
            return False
        if (focus in (self.skip_unchecked_cb, self.auto_rotate_cb)
                and key == wx.WXK_SPACE):
            return False

        if key == wx.WXK_DOWN:
            self.next_file()
            return True

        if key == wx.WXK_UP:
            self.previous_file()
            return True

        if key == wx.WXK_PAGEDOWN:
            self.page_down()
            return True

        if key == wx.WXK_PAGEUP:
            self.page_up()
            return True

        if key in (ord("X"), ord("x"), wx.WXK_SPACE):
            if key == wx.WXK_SPACE:
                enabled = self.toggle_key_mode in ("Space", "X + Space")
            else:
                enabled = self.toggle_key_mode in ("X", "X + Space")
            if enabled:
                self.toggle_selected_file()
            # Consume disabled keys too: otherwise native ListCtrl handling
            # could still toggle a checkbox with Space in X-only mode.
            return True

        if key == wx.WXK_F11:
            self.viewer_frame.toggle_fullscreen()
            return True

        if key == wx.WXK_ESCAPE:
            self.viewer_frame.exit_fullscreen()
            return True

        return False

    # --------------------------------------------------------
    # Folder operations
    # --------------------------------------------------------

    def on_open_folder(self, _event):
        initial = (
            self.folder or self.config.get("last_directory")
            or str(Path.home())
        )

        with wx.DirDialog(
            self, "Select FITS folder",
            defaultPath=initial, style=wx.DD_DEFAULT_STYLE,
        ) as dlg:
            if dlg.ShowModal() != wx.ID_OK:
                return

            self.open_folder_path(dlg.GetPath())

    def open_folder_path(self, folder, initial_file=None):
        self.folder = os.path.abspath(folder)
        self.path_label.SetLabel(self.folder)
        self.config["last_directory"] = (self.folder)
        save_app_config(self.config)
        state = load_folder_state(self.folder)
        self.hidden_names = (state["hidden"])
        self.scan_folder()
        self.hfr_stats, self.star_stats = quality_statistics(self.all_files)
        self.update_stats_label()
        self.reference_side = ""
        self.reference_initialized = False
        if self.auto_rotate:
            self.initialize_reference()
        self.rebuild_list(initial_file=initial_file)
        self.update_trash_button()
        self.update_counters()

    def update_stats_label(self):
        hfr = (f"{self.hfr_stats[0]:.2f} ± {self.hfr_stats[1]:.2f}"
               if self.hfr_stats is not None else "—")
        stars = (f"{self.star_stats[0]:.0f} ± {self.star_stats[1]:.0f}"
                 if self.star_stats is not None else "—")
        self.stats_label.SetLabel(f"HFR: {hfr}    |    Stars: {stars}")
        hfr_flags = {WARNING_COLOR: 0, ALERT_COLOR: 0}
        star_flags = {WARNING_COLOR: 0, ALERT_COLOR: 0}
        for path in self.all_files:
            hfr_raw, star_raw = parse_name_info(path)
            for raw, stats, direction, counts in (
                (hfr_raw, self.hfr_stats, +1, hfr_flags),
                (star_raw, self.star_stats, -1, star_flags),
            ):
                color = quality_color(raw, stats, direction)
                if color:
                    counts[color] += 1
        self.stats_label.SetToolTip(
            "Mean ± population standard deviation.\n"
            "Orange: > 2 sigma and <= 3 sigma; red: > 3 sigma.\n"
            f"HFR: {hfr_flags[WARNING_COLOR]} orange, "
            f"{hfr_flags[ALERT_COLOR]} red.\n"
            f"Stars: {star_flags[WARNING_COLOR]} orange, "
            f"{star_flags[ALERT_COLOR]} red.\n"
            "Counts refer to the population when the folder was opened.\n"
            "Statistics are refreshed only by opening a folder."
        )
        self.stats_label.GetParent().Layout()

    def initialize_reference(self):
        if not self.reference_initialized and self.folder:
            self.reference_side = reference_pier_side(self.all_files)
            self.reference_initialized = True

    def on_auto_rotate(self, _event):
        self.auto_rotate = self.auto_rotate_cb.GetValue()
        self.config["auto_rotate"] = self.auto_rotate
        save_app_config(self.config)
        if self.auto_rotate:
            self.initialize_reference()
        self.show_current()
        wx.CallAfter(self.list.SetFocus)

    def scan_folder(self):
        found = []

        try:
            for entry in os.scandir(self.folder):
                if not entry.is_file():
                    continue

                low = entry.name.lower()

                if any(low.endswith(ext) for ext in SUPPORTED_EXTENSIONS):
                    found.append(entry.path)

        except Exception as err:
            wx.MessageBox(
                f"No se pudo leer la carpeta:\n\n{err}", "FITS Browser",
                wx.OK | wx.ICON_ERROR, self,
            )
            found = []

        self.all_files = sorted(
            found, key=lambda p: (os.path.basename(p).lower()),
        )

        # Remove stale hidden marks for files no longer present.
        present_names = {os.path.basename(p) for p in self.all_files}
        cleaned_hidden = {
            name
            for name in self.hidden_names if name in present_names
        }

        if cleaned_hidden != self.hidden_names:
            self.hidden_names = cleaned_hidden

            try:
                save_folder_state(self.folder, self.hidden_names)
            except Exception:
                pass

    # --------------------------------------------------------
    # Sorting / list build
    # --------------------------------------------------------

    def on_only_hidden(self, _event):
        self.rebuild_list()

    def on_column_click(self, event):
        column = event.GetColumn()

        if column == self.sort_column:
            self.sort_reverse = (not self.sort_reverse)
        else:
            self.sort_column = column
            self.sort_reverse = False

        self.rebuild_list()

    def _sort_display_files(self):
        column = self.sort_column

        if column in (self.COL_HFR, self.COL_STARS):
            valid = []
            missing = []

            for path in self.display_files:
                hfr, stars = parse_name_info(path)
                raw = (hfr if column == self.COL_HFR else stars)

                if raw == "":
                    missing.append(path)
                    continue

                try:
                    value = (
                        float(raw) if column == self.COL_HFR else int(raw)
                    )
                except ValueError:
                    missing.append(path)
                    continue

                valid.append((value, path))

            valid.sort(
                key=lambda item: (item[0], os.path.basename(item[1]).lower()),
                reverse=self.sort_reverse,
            )
            missing.sort(key=lambda p: (os.path.basename(p).lower()))
            self.display_files = ([p for _, p in valid] + missing)

            return

        if column == self.COL_USE:
            self.display_files.sort(
                key=lambda p: (
                    os.path.basename(p) in self.hidden_names,
                    os.path.basename(p).lower(),
                ), reverse=self.sort_reverse,
            )

            return

        self.display_files.sort(
            key=lambda p: (os.path.basename(p).lower()),
            reverse=self.sort_reverse,
        )

    def update_column_labels(self):
        labels = {
            self.COL_USE: "Use", self.COL_NAME: "File",
            self.COL_HFR: "HFR", self.COL_STARS: "Stars",
        }

        for col, label in labels.items():
            if col == self.sort_column:
                label += (" ▼" if self.sort_reverse else " ▲")

            item = self.list.GetColumn(col)
            item.SetText(label)
            self.list.SetColumn(col, item)

    def rebuild_list(self, initial_file=None):
        previous = self.current_path
        self.rebuilding_list = True

        try:
            self.list.DeleteAllItems()

            if self.only_hidden_cb.GetValue():
                self.display_files = [
                    p
                    for p in self.all_files if os.path.basename(p)
                    in self.hidden_names
                ]
            else:
                # Normal view ALWAYS shows all FITS.
                self.display_files = list(self.all_files)

            self._sort_display_files()
            self.update_column_labels()

            for row, path in enumerate(self.display_files):
                name = os.path.basename(path)
                hfr, stars = parse_name_info(path)
                index = self.list.InsertStringItem(row, "", it_kind=1)
                self.list.SetStringItem(index, self.COL_NAME, name)
                self.list.SetStringItem(index, self.COL_HFR, hfr)
                self.list.SetStringItem(index, self.COL_STARS, stars)
                self.set_quality_cell(index, self.COL_HFR, hfr,
                                      self.hfr_stats, +1)
                self.set_quality_cell(index, self.COL_STARS, stars,
                                      self.star_stats, -1)
                active = (name not in self.hidden_names)
                self.check_list_item(index, active)

            if not self.display_files:
                self.current_path = None
                self.viewer_frame.status.SetLabel("No hay FITS visibles.")
                self.update_trash_button()
                return

            requested_index = next(
                (i for i, path in enumerate(self.display_files)
                 if initial_file is not None
                 and os.path.normcase(path) == os.path.normcase(initial_file)),
                None,
            )
            if requested_index is not None:
                index = requested_index
            elif previous in self.display_files:
                index = (self.display_files.index(previous))
            else:
                index = 0

            if (
                requested_index is None and not self.only_hidden_cb.GetValue()
                and not self._is_navigable_index(index)
            ):
                forward = self._find_next_navigable(index - 1, +1)

                if forward is not None:
                    index = forward
                else:
                    backward = self._find_next_navigable(
                        len(self.display_files), -1,
                    )

                    if backward is not None:
                        index = backward

        finally:
            self.rebuilding_list = False

        self.select_index(index)
        wx.CallAfter(self.list.SetFocus)
        self.update_trash_button()
        self.update_counters()

    # --------------------------------------------------------
    # Checkbox / hidden state
    # --------------------------------------------------------

    def set_quality_cell(self, row, column, raw, stats, direction):
        color = quality_color(raw, stats, direction)
        if color:
            item = self.list.GetItem(row, column)
            item.SetTextColour(wx.Colour(color))
            item.SetMask(item.GetMask() | ulc.ULC_MASK_FONTCOLOUR)
            self.list.SetItem(item)

    def check_list_item(self, index, active):
        item = self.list.GetItem(index, self.COL_USE)
        item.Check(bool(active))
        self.list.SetItem(item)

    def on_item_check_changed(self, event):
        if self.rebuilding_list:
            return
        row = event.GetIndex()
        if not (0 <= row < len(self.display_files)):
            return
        path = self.display_files[row]
        name = os.path.basename(path)
        active = self.list.IsItemChecked(row, self.COL_USE)
        if active:
            self.hidden_names.discard(name)
        else:
            self.hidden_names.add(name)
        self.save_hidden_state()
        if active and self.only_hidden_cb.GetValue():
            wx.CallAfter(self.rebuild_list)
        self.update_trash_button()
        self.update_counters()

    def set_file_active(self, index, active):
        ("Set one row active/hidden and update the persistent model "
         "explicitly."
         """

        Programmatic checkbox changes do not rely on emitted events.
        This keeps keyboard X and bulk
        operations synchronized with hidden_names.
        """)
        if not (0 <= index < len(self.display_files)):
            return

        path = self.display_files[index]
        name = os.path.basename(path)
        old_guard = self.rebuilding_list
        self.rebuilding_list = True

        try:
            self.check_list_item(index, active)
        finally:
            self.rebuilding_list = old_guard

        if active:
            self.hidden_names.discard(name)
        else:
            self.hidden_names.add(name)

        self.save_hidden_state()
        self.update_trash_button()
        self.update_counters()

    def on_all_checkbox(self, _event):
        # "All" always acts on every FITS in the current folder,
        # independently of the Hidden filter.
        state = self.all_cb.Get3StateValue()

        if state == wx.CHK_CHECKED:
            self.hidden_names.clear()

        elif state == wx.CHK_UNCHECKED:
            self.hidden_names = {
                os.path.basename(path)
                for path in self.all_files
            }

        else:
            # Mixed is display-only. If an unusual platform/theme lets the
            # user land on it, simply restore the state derived from files.
            self.update_all_checkbox()
            return

        self.save_hidden_state()
        self.rebuild_list()
        self.update_trash_button()
        self.update_counters()

    def update_all_checkbox(self):
        total = len(self.all_files)

        if total == 0:
            state = wx.CHK_UNCHECKED
        else:
            hidden = sum(
                1
                for path in self.all_files
                if os.path.basename(path) in self.hidden_names
            )

            if hidden == 0:
                state = wx.CHK_CHECKED
            elif hidden == total:
                state = wx.CHK_UNCHECKED
            else:
                state = wx.CHK_UNDETERMINED

        self.all_cb.Set3StateValue(state)

    def save_hidden_state(self):
        if not self.folder:
            return

        try:
            save_folder_state(self.folder, self.hidden_names)

        except Exception as err:
            wx.MessageBox(
                ("No se pudo guardar el estado " f"de selección:\n\n{err}"),
                "FITS Browser", wx.OK | wx.ICON_WARNING, self,
            )

    def toggle_selected_file(self):
        index = self.selected_index()

        if index is None:
            return

        if not (0 <= index < len(self.display_files)):
            return

        new_state = (not self.list.IsItemChecked(index))
        self.set_file_active(index, new_state)

        # In Hidden-only view, re-selecting a file means it no longer
        # belongs in the filtered list.
        if (self.only_hidden_cb.GetValue() and new_state):
            self.rebuild_list()

    # --------------------------------------------------------
    # Navigation
    # --------------------------------------------------------

    def selected_index(self):
        index = self.list.GetFirstSelected()

        if index == -1:
            return None

        return index

    def _is_navigable_index(self, index):
        if not (0 <= index < len(self.display_files)):
            return False

        if self.only_hidden_cb.GetValue() or not self.skip_unchecked:
            return True

        name = os.path.basename(self.display_files[index])

        return (name not in self.hidden_names)

    def _find_next_navigable(self, start_index, direction):
        i = start_index + direction

        while (0 <= i < len(self.display_files)):
            if self._is_navigable_index(i):
                return i

            i += direction

        return None

    def clear_selection(self):
        item = self.list.GetFirstSelected()

        while item != -1:
            self.list.SetItemState(
                item, 0, ulc.ULC_STATE_SELECTED | ulc.ULC_STATE_FOCUSED,
            )
            item = self.list.GetNextSelected(item)

    def select_index(self, index):
        if not self.display_files:
            return

        index = max(0, min(index, len(self.display_files) - 1))
        self.clear_selection()
        self.list.SetItemState(
            index, ulc.ULC_STATE_SELECTED
            | ulc.ULC_STATE_FOCUSED, ulc.ULC_STATE_SELECTED
            | ulc.ULC_STATE_FOCUSED,
        )
        self.list.EnsureVisible(index)
        path = self.display_files[index]

        if path != self.current_path:
            self.current_path = path
            self.show_current()

        else:
            self.show_current()

    def on_list_selected(self, event):
        if self.rebuilding_list:
            return

        index = event.GetIndex()

        if not (0 <= index < len(self.display_files)):
            return

        path = self.display_files[index]

        if path != self.current_path:
            self.current_path = path
            self.show_current()

    def on_list_activated(self, event):
        index = event.GetIndex()

        if (0 <= index < len(self.display_files)):
            self.current_path = (self.display_files[index])
            self.show_current()

        self.viewer_frame.bring_front()

    def next_file(self):
        if not self.display_files:
            return

        index = self.selected_index()

        if index is None:
            index = -1

        target = self._find_next_navigable(index, +1)

        if target is not None:
            self.select_index(target)

    def previous_file(self):
        if not self.display_files:
            return

        index = self.selected_index()

        if index is None:
            index = len(self.display_files)

        target = self._find_next_navigable(index, -1)

        if target is not None:
            self.select_index(target)

    def page_down(self):
        if not self.display_files:
            return

        index = self.selected_index()

        if index is None:
            index = -1

        target = index

        for _ in range(10):
            found = self._find_next_navigable(target, +1)

            if found is None:
                break

            target = found

        if (target != index and 0 <= target < len(self.display_files)):
            self.select_index(target)

    def page_up(self):
        if not self.display_files:
            return

        index = self.selected_index()

        if index is None:
            index = len(self.display_files)

        target = index

        for _ in range(10):
            found = self._find_next_navigable(target, -1)

            if found is None:
                break

            target = found

        if (target != index and 0 <= target < len(self.display_files)):
            self.select_index(target)

    # --------------------------------------------------------
    # Preview
    # --------------------------------------------------------

    def current_position_text(self):
        if (
            not self.current_path or self.current_path
            not in self.display_files
        ):
            return ""

        index = self.display_files.index(self.current_path)

        return (f"{index + 1} / " f"{len(self.display_files)}")

    def show_current(self):
        if not self.current_path:
            return

        path = self.current_path
        position_text = (self.current_position_text())
        cached = self.preview_manager.get(path)

        if cached is not None:
            self.show_oriented_result(cached, position_text)

        else:
            self.viewer_frame.show_loading(path, position_text)

            def callback(result_or_error, requested_path=path):
                self.preview_callback(requested_path, result_or_error)

            self.preview_manager.request(path, callback=callback)

        self.preload_neighbors()

    def preview_callback(self, requested_path, result_or_error):
        if (requested_path != self.current_path):
            return

        position_text = (self.current_position_text())

        if isinstance(result_or_error, Exception):
            self.viewer_frame.show_error(
                requested_path, result_or_error, position_text,
            )
        else:
            self.show_oriented_result(result_or_error, position_text)

    def show_oriented_result(self, result, position_text):
        displayed = oriented_preview(result, self.auto_rotate, self.reference_side)
        self.viewer_frame.show_result(displayed, position_text)

    def preload_neighbors(self):
        if (
            not self.current_path or self.current_path
            not in self.display_files
        ):
            return

        index = self.display_files.index(self.current_path)

        # Preload the next/previous navigable frame according to the
        # current Skip unchecked preference and Hidden filter.
        for direction in (-1, +1):
            neighbor = (self._find_next_navigable(index, direction))

            if neighbor is not None:
                self.preview_manager.request(
                    self.display_files[neighbor], callback=None,
                )

    def trashed_count(self):
        if not self.folder:
            return 0

        # Trashed is meaningful for LIGHT or LIGHTS: count FITS currently
        # stored in the corresponding sibling removed folder.
        if not self.is_light_folder():
            return 0

        removed = self.removed_folder_path()

        if not removed.exists() or not removed.is_dir():
            return 0

        count = 0

        try:
            for entry in os.scandir(removed):
                if not entry.is_file():
                    continue

                low = entry.name.lower()

                if any(low.endswith(ext) for ext in SUPPORTED_EXTENSIONS):
                    count += 1
        except Exception:
            return 0

        return count

    def update_counters(self, action_text=""):
        total = len(self.all_files)
        hidden = sum(
            1
            for path in self.all_files
            if os.path.basename(path) in self.hidden_names
        )
        selected = total - hidden
        trashed = self.trashed_count()
        text = (
            f"Selected: {selected}    "
            f"Hidden: {hidden}    "
            f"Trashed: {trashed}"
        )

        if action_text:
            text += f"    |    {action_text}"

        self.counter_label.SetLabel(text)
        self.counter_label.GetParent().Layout()
        self.update_all_checkbox()

    # --------------------------------------------------------
    # Send2Trash
    # --------------------------------------------------------

    def is_light_folder(self):
        return (
            bool(self.folder) and Path(self.folder).name.lower()
            in LIGHT_FOLDER_NAMES
        )

    def removed_folder_name(self):
        # Standard destination for both LIGHT and LIGHTS.
        return "LIGHT_removed"

    def removed_folder_path(self):
        if not self.folder:
            return None

        return (Path(self.folder).parent / self.removed_folder_name())

    def hidden_files_in_current_folder(self):
        if not self.folder:
            return []

        result = []

        for path in self.all_files:
            name = os.path.basename(path)

            if name in self.hidden_names:
                result.append(path)

        return result

    def update_trash_button(self):
        # Available in either LIGHT or LIGHTS.
        # If there are no hidden files, pressing it simply does nothing.
        self.trash_button.Enable(self.is_light_folder())

    def on_send_to_trash(self, _event):
        if not self.folder:
            return

        if not self.is_light_folder():
            return

        hidden_files = self.hidden_files_in_current_folder()

        if not hidden_files:
            self.update_counters()
            return

        destination = self.removed_folder_path()
        duplicates = [Path(path).name for path in hidden_files
                      if os.path.lexists(destination / Path(path).name)]
        overwrite = set()

        if duplicates:
            details = "\n".join(duplicates[:8])
            if len(duplicates) > 8:
                details += f"\n... ({len(duplicates) - 8} más)"

            answer = wx.MessageBox(
                f"{len(duplicates)} archivo(s) ya existen en LIGHT_removed:\n\n"
                f"{details}\n\n"
                "Sí: reemplazar esos archivos por los de LIGHT.\n"
                "No: omitir los duplicados y mover los demás.\n"
                "Cancelar: no mover ningún archivo.",
                "Send2Trash - duplicados",
                wx.YES_NO | wx.CANCEL | wx.NO_DEFAULT | wx.ICON_WARNING,
                self,
            )
            if answer == wx.YES:
                overwrite = set(duplicates)
            elif answer != wx.NO:
                return

        destination.mkdir(parents=True, exist_ok=True)
        moved = []
        skipped = []
        failed = []

        for source_str in hidden_files:
            source = Path(source_str)
            target = destination / source.name

            try:
                if os.path.lexists(target):
                    if source.name not in overwrite:
                        skipped.append(source.name)
                        continue

                    # Replacing a hardlink to the same file may be a no-op.
                    # Remove only the source link if both are regular links
                    # to the same underlying file, not symbolic links.
                    if (not source.is_symlink() and not target.is_symlink()
                            and os.path.samefile(source, target)):
                        source.unlink()
                    else:
                        # Do not delete the destination before moving: a failed
                        # replacement must leave the existing FITS intact.
                        os.replace(source, target)
                else:
                    shutil.move(str(source), str(target))

                moved.append(source.name)

            except Exception as err:
                failed.append((source.name, str(err)))

        # Successfully moved files no longer exist in LIGHT, so remove
        # their hidden markers from the current-folder state.
        self.hidden_names.difference_update(moved)

        try:
            save_folder_state(self.folder, self.hidden_names)
        except Exception as err:
            failed.append(
                (STATE_FILENAME, f"No se pudo actualizar el estado: {err}")
            )

        self.scan_folder()
        self.rebuild_list()
        self.update_trash_button()

        # Normal operation stays silent apart from the updated counters.
        # Report any duplicates that were deliberately skipped.
        self.update_counters()

        if skipped:
            wx.MessageBox(
                (
                    f"{len(skipped)} file(s) duplicada(s) ya existen en "
                    f"{self.removed_folder_name()} y NO se movieron.\n\n"
                    "Permanecen en la carpeta de origen."
                ), "Send2Trash - duplicados",
                wx.OK | wx.ICON_WARNING, self,
            )

        if failed:
            details = "\n".join(f"{name}: {err}" for name, err in failed[:8])

            if len(failed) > 8:
                details += "\n..."

            wx.MessageBox(
                (
                    f"{len(failed)} error(es) al mover archivos:\n\n"
                    f"{details}"
                ), "Send2Trash - error",
                wx.OK | wx.ICON_ERROR, self,
            )

    # --------------------------------------------------------
    # Close
    # --------------------------------------------------------

    def on_close(self, event):
        self.preview_manager.shutdown()

        try:
            self.viewer_frame.Destroy()
        except Exception:
            pass

        self.Destroy()


# ============================================================
# APP
# ============================================================

class FitsBrowserApp(wx.App):
    def OnInit(self):
        frame = BrowserFrame(sys.argv[1] if len(sys.argv) > 1 else None)
        frame.Show()
        self.SetTopWindow(frame)
        return True


if __name__ == "__main__":
    app = FitsBrowserApp(False)
    app.MainLoop()
