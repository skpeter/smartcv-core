from io import BytesIO
import base64
import os
import sys

_parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(errors="replace")
    try:
        from .update import ensure_ca_bundle, maybe_update
    except ImportError:
        from update import ensure_ca_bundle, maybe_update
    ensure_ca_bundle()
    maybe_update()
    try:
        from .ensure_config import run_first_time_setup
    except ImportError:
        from ensure_config import run_first_time_setup
    run_first_time_setup()
    print("Initializing...")
    from core.core import main
    main()
    sys.exit(0)
else:
    try:
        from .update import ensure_ca_bundle
    except ImportError:
        try:
            from update import ensure_ca_bundle
        except ImportError:
            ensure_ca_bundle = None
    if ensure_ca_bundle is not None:
        ensure_ca_bundle()

try:
    from .paddle_bootstrap import ensure_paddle
except ImportError:
    from paddle_bootstrap import ensure_paddle
ensure_paddle()

try:
    from .ocr_parse import paddle_texts as _paddle_texts
except ImportError:
    from ocr_parse import paddle_texts as _paddle_texts

import logging
import obsws_python as obsws
from obsws_python.error import OBSSDKRequestError
from datetime import datetime
import requests
import traceback
import pygetwindow as gw
import mss
import asyncio
import websockets
import json
import gc
from paddleocr import PaddleOCR
import threading
import numpy as np
import cv2
try:
    from . import broadcast
    from . import dialog
except ImportError:
    import broadcast
    import dialog
from typing import Callable, Dict, List, Optional
from PIL import Image, ImageFile
import configparser
import time


ImageFile.LOAD_TRUNCATED_IMAGES = True

config = configparser.ConfigParser(interpolation=None)
config.read('config.ini', encoding='utf-8')
processing_message = False
reader = PaddleOCR(
    ocr_version="PP-OCRv6",
    text_detection_model_name="PP-OCRv6_small_det",
    text_recognition_model_name="PP-OCRv6_small_rec",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)
ocr_stats = {"calls": 0, "ms_total": 0.0, "ms_samples": []}
_OCR_SAMPLE_CAP = 20000
refresh_rate = config.getfloat('settings', 'refresh_rate')
capture_mode = config.get('settings', 'capture_mode')
executable_title = config.get('settings', 'executable_title', fallback="")
logging.getLogger("obsws_python").setLevel(logging.CRITICAL)
OBS_TIMEOUT_S = 5
OBS_STATE_GRACE_S = 10.0
obs = None
_obs_down_since = None
_obs_messages = set()
_window_missing = False
base_height = 1080
base_width = 1920
_log_buffer: List[str] = []
_log_lock = threading.Lock()
_log_file = None
_log_path = None


def reset_ocr_stats() -> None:
    ocr_stats["calls"] = 0
    ocr_stats["ms_total"] = 0.0
    ocr_stats["ms_samples"] = []


def _note_ocr(ms: float) -> None:
    ocr_stats["calls"] += 1
    ocr_stats["ms_total"] += ms
    samples = ocr_stats["ms_samples"]
    if len(samples) < _OCR_SAMPLE_CAP:
        samples.append(ms)


def _ensure_log_file():
    global _log_file, _log_path
    if _log_file is not None:
        return
    os.makedirs("logs", exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_path = os.path.join("logs", f"smartcv_{stamp}.log")
    _log_file = open(_log_path, "a", encoding="utf-8")


def flush_log():
    """Write buffered console lines once per poll cycle."""
    with _log_lock:
        if not _log_buffer:
            return
        try:
            _ensure_log_file()
            _log_file.write("".join(_log_buffer))
            _log_file.flush()
        except OSError:
            pass
        _log_buffer.clear()


def print_with_time(*args, debug_only=False, with_time=True, **kwargs):
    """Print to console and buffer the same text for the session log.

    with_time=False appends to the current line (e.g. "No match" after a
    probe printed with end=' ') without a new timestamp, matching console.
    """
    if debug_only and not config.getboolean('settings', 'debug_mode', fallback=False):
        return
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    if with_time:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(timestamp, "-", *args, **kwargs)
        parts = (timestamp, "-", *args)
    else:
        print(*args, **kwargs)
        parts = args
    line = sep.join(str(a) for a in parts) + end
    with _log_lock:
        _log_buffer.append(line)


def _drop_obs():
    global obs
    client, obs = obs, None
    if client is not None:
        try:
            client.disconnect()
        except Exception:
            pass


def _note_obs_failure(payload, message):
    global _obs_down_since
    now = time.monotonic()
    if _obs_down_since is None:
        _obs_down_since = now
    elif now - _obs_down_since >= OBS_STATE_GRACE_S:
        payload['state'] = None
    if message not in _obs_messages:
        _obs_messages.add(message)
        print_with_time(message)


def _capture_obs(payload):
    global obs, _obs_down_since
    if obs is None:
        try:
            obs = obsws.ReqClient(
                host=config.get('obs', 'host', fallback='localhost'),
                port=config.get('obs', 'port', fallback=4455),
                password=config.get('obs', 'password', fallback=''),
                timeout=OBS_TIMEOUT_S,
            )
        except Exception as e:
            reason = str(e) or type(e).__name__
            _note_obs_failure(payload, f"Could not connect to OBS: {reason}. Retrying...")
            return None
    try:
        response = obs.get_source_screenshot(
            name=config.get('obs', 'source_title', fallback=""),
            img_format="webp",
            width=config.getint('obs', 'width', fallback=1920),
            height=config.getint('obs', 'height', fallback=1080),
            quality=95
        )
        img_str = response.image_data.split("base64,", 1)[-1]
        img = Image.open(BytesIO(base64.b64decode(img_str)))
    except Exception as e:
        if not isinstance(e, OBSSDKRequestError):
            _drop_obs()
        _note_obs_failure(payload, f"Error capturing screen from OBS: {e}. Retrying...")
        return None
    if _obs_down_since is not None:
        _obs_down_since = None
        _obs_messages.clear()
        print_with_time("OBS capture is working again.")
    return img


def capture_screen(payload):
    global _window_missing
    if capture_mode == 'obs':
        img = _capture_obs(payload)
        if img is None:
            return None, 1.0, 1.0
    elif capture_mode == 'game':
        windows = gw.getWindowsWithTitle(executable_title)
        if not windows:
            if not _window_missing:
                print_with_time(
                    f"Executable {executable_title} not found. Ensure it is running and visible.")
            _window_missing = True
            payload['state'] = None
            return None, 1.0, 1.0
        window = windows[0]
        if _window_missing:
            _window_missing = False
            print_with_time(f"Found executable {executable_title}")

        # Get the window's bounding box
        # Get the window's dimensions
        width = window.right - window.left
        height = window.bottom - window.top

        # Calculate target height for 16:9 aspect ratio
        target_height = int(width * (9 / 16))

        # If current height is larger than target, adjust top to crop from bottom
        if height > target_height:
            adjusted_top = window.bottom - target_height
        else:
            adjusted_top = window.top

        bbox = (window.left, adjusted_top, window.right, window.bottom)

        with mss.mss() as sct:
            # Capture the screen using the bounding box
            screenshot = sct.grab(bbox)
            img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

    # also return the scale of the image based off base resolution (1080p)
    image_width, image_height = img.size
    scale_x = image_width / base_width
    scale_y = image_height / base_height
    return img, scale_x, scale_y


def is_within_deviation(pixel, target_color, deviation):
    return np.all(np.abs(np.array(pixel[:3] if type(pixel) is tuple else [pixel, pixel, pixel]) - np.array(target_color)) <= 255 * deviation)


def find_color_runs_np(row, color, deviation=0.1):
    runs = []
    in_run = False
    start_x = 0
    for x, pixel in enumerate(row):
        if is_within_deviation(pixel, color, deviation):
            if not in_run:
                in_run = True
                start_x = x
        else:
            if in_run:
                in_run = False
                runs.append((start_x, x - 1))
    if in_run:
        runs.append((start_x, len(row) - 1))
    return runs


def merge_runs_with_margin(runs, margin, width):
    merged = []
    for start, end in runs:
        start = max(start - margin, 0)
        end = min(end + margin, width - 1)
        if not merged:
            merged.append((start, end))
        else:
            last_start, last_end = merged[-1]
            if start <= last_end + 1:
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
    return merged


def stitch_text_regions(image_array, y_line, color, margin=10, deviation=0.1):
    if image_array.ndim == 2:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2BGR)
    elif image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]
    bgr_image = image_array

    row = bgr_image[y_line]
    raw_runs = find_color_runs_np(row, color, deviation)
    if not raw_runs:
        return np.empty((0, 0, 0))

    width = image_array.shape[1]
    merged_runs = merge_runs_with_margin(raw_runs, margin, width)

    cropped_strips = []
    for start_x, end_x in merged_runs:
        strip = image_array[:, start_x:end_x + 1]
        cropped_strips.append(strip)

    total_width = sum(strip.shape[1] for strip in cropped_strips)
    stitched = np.zeros((image_array.shape[0], total_width, image_array.shape[2] if len(
        image_array.shape) == 3 else image_array.shape[0]), dtype=image_array.dtype)

    x_offset = 0
    for strip in cropped_strips:
        stitched[:, x_offset:x_offset + strip.shape[1]] = strip
        x_offset += strip.shape[1]

    return stitched


def resize_template(template, scale_x, scale_y):
    h, w = template.shape[:2]
    return cv2.resize(template, (int(w * scale_x), int(h * scale_y)), interpolation=cv2.INTER_AREA)


def detect_image(img, scale_x, scale_y, template_file: str, region: tuple[int, int, int, int] = None):
    # Crop the specific area
    if region:
        x, y, w, h = region
        img = img.crop((x, y, x + w, y + h))
    img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)

    # Load the template images
    template = cv2.imread(template_file, cv2.IMREAD_GRAYSCALE)

    if template is None:
        raise FileNotFoundError("Template image not found")

    template = resize_template(template, scale_x, scale_y)

    # Perform template matching
    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    del img
    gc.collect()
    return np.max(res)


def get_color_match_in_region(img, region: tuple[int, int, int, int], target_color: tuple | list[tuple], deviation: float = 0.15):
    x, y, w, h = region
    cropped_area = img.crop((x, y, x + w, y + h))
    width, height = cropped_area.size
    total_pixels = width * height

    # Ensure target_color is a list of tuples
    if isinstance(target_color, tuple) and not isinstance(target_color[0], (tuple, list)):
        target_color = [target_color]

    matches = {i: 0 for i in range(len(target_color))}

    for i in range(width):
        for j in range(height):
            pixel = cropped_area.getpixel((i, j))
            if isinstance(pixel, int):
                pixel = (pixel, pixel, pixel)
            for idx, color in enumerate(target_color):
                if is_within_deviation(pixel, color, deviation):
                    matches[idx] += 1
                    break  # Only count a pixel for the first matching color

    # Return match ratios for each color
    if len(matches) > 1:
        return {idx: count / total_pixels for idx, count in matches.items()}
    else:
        return list(matches.values())[0] / total_pixels


def remove_neighbor_duplicates(input_list):
    if not input_list:
        return []

    result = [input_list[0]]
    for item in input_list[1:]:
        if item != result[-1]:
            result.append(item)
    return result


def crop_inner_area(img, region: tuple[int, int]):
    x, w = region
    left = img.crop((0, 0, x, img.height))
    right = img.crop((x + w, 0, img.width, img.height))
    # Create a new image with the combined width
    new_width = left.width + right.width
    new_img = Image.new("RGB", (new_width, img.height))

    # Paste both parts side by side
    new_img.paste(left, (0, 0))
    new_img.paste(right, (left.width, 0))
    return new_img


def read_text(img, region: tuple[int, int, int, int] = None, colored: bool = False, contrast: int = 1, allowlist: str = None, low_text=0.4):
    if region:
        x, y, w, h = region
        img = img.crop((x, y, x + w, y + h))

    if not colored:
        img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    else:
        img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if contrast:
        img = cv2.convertScaleAbs(img, alpha=contrast, beta=-(contrast * 50))
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    t0 = time.perf_counter()
    raw = reader.predict(img)
    _note_ocr((time.perf_counter() - t0) * 1000.0)
    result = _paddle_texts(raw, allowlist=allowlist, low_text=low_text)
    if config.getboolean('settings', 'debug_mode', fallback=False):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"dev/{timestamp}_{'_'.join(result) if isinstance(result, list) else ''}_{np.random.randint(10, 100):02d}.png"
        cv2.imwrite(filename, img)
    del img
    gc.collect()

    return result


def run_detection_loop(
    state_to_functions: Dict[Optional[str], List[Callable]],
    payload: dict,
):
    while True:
        start_time = time.time()
        try:
            # Capture the screen ONCE per loop
            img, scale_x, scale_y = capture_screen(payload)
            functions = []
            if img is not None:
                functions = state_to_functions.get(payload.get('state'), [])
            for func in functions:
                if not func:
                    continue
                func(payload, img, scale_x, scale_y)
        except Exception as e:
            print_with_time(f"Error: {str(e)}")
            print_with_time("Stack trace:")
            print_with_time(traceback.format_exc().rstrip())
        finally:
            # One file write per poll so bursty console output stays cheap on disk.
            flush_log()
        elapsed = time.time() - start_time
        sleep_time = refresh_rate - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


async def send_data(payload, websocket):
    try:
        while True:
            try:
                data = json.dumps(payload)
            except Exception:
                await asyncio.sleep(refresh_rate)
                continue
            size = len(data.encode('utf-8'))
            if size > 1024 * 1024:  # 1MB
                print_with_time(f"Warning: Large payload size ({size} bytes)")
            await websocket.send(json.dumps(payload))
            await asyncio.sleep(refresh_rate)
    except websockets.exceptions.ConnectionClosedOK:
        pass
    except websockets.exceptions.ConnectionClosedError as e:
        if "no close frame received or sent" not in str(e):
            print_with_time(f"Connection error from client: {e}")


async def receive_data(payload: dict, websocket):
    try:
        async for message in websocket:
            if "confirm-entrants:" in message and processing_message is False and config.get('settings', 'capture_mode') == 'game':
                print_with_time(
                    "Received request to confirm players:",
                    str(message).replace("confirm-entrants:", "").strip().split(":"),
                )
                if str(payload['players'][0]['name']) in str(message) and str(payload['players'][1]['name']) in str(message):
                    return True

                def doTask():
                    global processing_message
                    processing_message = True
                    players = str(message).replace(
                        "confirm-entrants:", "").strip().split(":")
                    chosen_player = dialog.choose_player_side(
                        players[0], players[1])
                    if chosen_player == players[0]:
                        payload['players'][0]['name'] = players[0]
                        payload['players'][1]['name'] = players[1]
                    elif chosen_player == players[1]:
                        payload['players'][0]['name'] = players[1]
                        payload['players'][1]['name'] = players[0]
                    processing_message = False
                threading.Thread(target=doTask, daemon=True).start()
                time.sleep(refresh_rate)
    except websockets.exceptions.ConnectionClosedOK:
        pass
    except websockets.exceptions.ConnectionClosedError as e:
        if "no close frame received or sent" not in str(e):
            print_with_time(f"Connection error from client: {e}")


async def handle_connection(websocket, payload: dict):
    send_task = asyncio.create_task(send_data(payload, websocket))
    receive_task = asyncio.create_task(receive_data(payload, websocket))
    done, pending = await asyncio.wait(
        [send_task, receive_task],
        return_when=asyncio.FIRST_COMPLETED,
    )
    for task in pending:
        task.cancel()


def start_websocket_server(payload: dict):
    import websockets
    import asyncio

    async def start_server(payload: dict):
        async with websockets.serve(
            lambda ws: handle_connection(ws, payload),
            "0.0.0.0",
            config.getint('settings', 'server_port'),
            ping_interval=60,
            ping_timeout=90,
            close_timeout=15
        ):
            await asyncio.Future()  # run forever
    asyncio.run(start_server(payload))


def main():
    import atexit
    import routines
    try:
        from build_info import __version__  # type: ignore
    except Exception:
        __version__ = "DEV"
    print(f"Welcome to {routines.client_name.upper()} - build: {__version__}")
    atexit.register(flush_log)
    _ensure_log_file()
    threading.Thread(target=broadcast.broadcast_device_info, args=(
        routines.client_name,), daemon=True).start()
    threading.Thread(
        target=start_websocket_server, args=(routines.payload,), daemon=True).start()
    print_with_time(
        "All systems go. Please head to the character or stage selection screen to start detection.")
    print_with_time(f"Session log: {_log_path}")
    run_detection_loop(routines.states_to_functions, routines.payload)
