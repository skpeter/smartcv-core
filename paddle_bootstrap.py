"""First-run PaddlePaddle install. Frozen exe has no paddle; wheels go to AppData."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote, urljoin

import requests

try:
    from .gpu_detect import GpuInfo, detect_gpu
except ImportError:
    from gpu_detect import GpuInfo, detect_gpu

# 3.3.x oneDNN crashes on PP-OCRv6. 3.2.2 keeps that CPU backend.
PADDLE_VERSION = "3.2.2"
MARKER_NAME = "smartcv-paddle.json"
BOOTSTRAP_REV = 1
LOCK_NAME = ".setup.lock"
GPU_COMPUTE_MIN_WINDOWS = 7.5
GPU_COMPUTE_BELOW = 10.0
STALE_LOCK_SEC = 2 * 60 * 60

# Stay in the freeze / site-packages — do not unpack into vendor dir.
SKIP_DEPS = {
    "numpy", "pillow", "pil", "opencv-python", "opencv-contrib-python",
    "setuptools", "pip", "wheel", "paddleocr", "requests", "certifi",
    "packaging",
}

INDEX_CPU = "https://www.paddlepaddle.org.cn/packages/stable/cpu/"
INDEX_CU126 = "https://www.paddlepaddle.org.cn/packages/stable/cu126/"


def ensure_paddle() -> None:
    try:
        from .update import ensure_ca_bundle
    except ImportError:
        try:
            from update import ensure_ca_bundle
        except ImportError:
            ensure_ca_bundle = None
    if ensure_ca_bundle is not None:
        ensure_ca_bundle()

    _prepare_pdx_cache_home()
    gpu = detect_gpu()
    variant = pick_variant(gpu)
    py_tag = f"{sys.version_info.major}.{sys.version_info.minor}"

    if not getattr(sys, "frozen", False) and _site_paddle_ok(variant):
        return

    def setup():
        pkg_dir, chosen = _choose_install(_pkg_dir(), variant, py_tag, gpu)
        _install_if_needed(pkg_dir, chosen, py_tag, gpu)
        return pkg_dir, chosen

    pkg_dir, variant = _with_lock(_pkg_dir().parent, setup)
    _activate(pkg_dir)
    _verify(variant)


def _gpu_build_supports(compute: float | None) -> bool:
    if compute is None or compute >= GPU_COMPUTE_BELOW:
        return False
    return sys.platform != "win32" or compute >= GPU_COMPUTE_MIN_WINDOWS


def pick_variant(gpu: GpuInfo) -> str:
    if sys.platform == "darwin":
        return "cpu"
    if gpu.kind != "nvidia" or not _gpu_build_supports(gpu.compute):
        return "cpu"
    return "cu126"


def _choose_install(
    primary: Path, variant: str, py_tag: str, gpu: GpuInfo,
) -> tuple[Path, str]:
    if variant != "cpu" or _marker_ok(primary, "cpu", py_tag):
        return primary, variant
    marker = _read_marker(primary) or {}
    if (gpu.compute is None and _gpu_build_supports(marker.get("compute"))
            and _marker_ok(primary, "cu126", py_tag)):
        return primary, "cu126"
    if gpu.kind == "nvidia" or marker.get("variant") == "cu126":
        return primary.with_name(primary.name + "-cpu"), "cpu"
    return primary, "cpu"


def _pkg_dir() -> Path:
    override = os.environ.get("SMARTCV_PADDLE_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "SmartCV" / "paddle"


def _prepare_pdx_cache_home() -> None:
    """Point PaddleX model cache at AppData before paddleocr/paddlex import."""
    if os.environ.get("PADDLE_PDX_CACHE_HOME"):
        return
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(_pkg_dir() / "paddlex")


def _site_paddle_ok(wanted: str) -> bool:
    import importlib.util
    from packaging.version import Version

    spec = importlib.util.find_spec("paddle")
    if spec is None or not spec.origin:
        return False
    try:
        import paddle
        if Version(paddle.__version__.split("+")[0]) != Version(PADDLE_VERSION):
            return False
    except Exception:
        return False
    if wanted == "cpu":
        return True
    try:
        return bool(paddle.device.is_compiled_with_cuda())
    except Exception:
        return False


def _read_marker(pkg_dir: Path) -> dict | None:
    path = pkg_dir / MARKER_NAME
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_marker(
    pkg_dir: Path, variant: str, py_tag: str, compute: float | None = None,
) -> None:
    data = {
        "variant": variant,
        "paddle": PADDLE_VERSION,
        "py": py_tag,
        "platform": sys.platform,
        "rev": BOOTSTRAP_REV,
        "compute": compute,
    }
    (pkg_dir / MARKER_NAME).write_text(json.dumps(data, indent=2), encoding="utf-8")


def _marker_ok(pkg_dir: Path, variant: str, py_tag: str) -> bool:
    m = _read_marker(pkg_dir)
    if not m:
        return False
    if m.get("py") != py_tag or m.get("platform") != sys.platform:
        return False
    if m.get("paddle") != PADDLE_VERSION:
        return False
    if m.get("rev") != BOOTSTRAP_REV:
        return False
    return m.get("variant") == variant


def _with_lock(parent: Path, fn):
    parent.mkdir(parents=True, exist_ok=True)
    lock = parent / LOCK_NAME
    if lock.exists():
        try:
            age = time.time() - lock.stat().st_mtime
            if age > STALE_LOCK_SEC:
                shutil.rmtree(lock, ignore_errors=True)
        except OSError:
            pass
    deadline = time.time() + 60 * 30
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.time() > deadline:
                raise RuntimeError("Timed out waiting for PaddlePaddle setup lock")
            time.sleep(0.5)
    try:
        return fn()
    finally:
        shutil.rmtree(lock, ignore_errors=True)


def _project_for(variant: str) -> str:
    return "paddlepaddle" if variant == "cpu" else "paddlepaddle-gpu"


def _index_for(variant: str) -> str:
    return INDEX_CPU if variant == "cpu" else INDEX_CU126


def _install_if_needed(
    pkg_dir: Path, variant: str, py_tag: str, gpu: GpuInfo,
) -> None:
    paddle_dir = pkg_dir / "paddle"
    if _marker_ok(pkg_dir, variant, py_tag) and paddle_dir.is_dir():
        compute = gpu.compute
        if compute is None:
            compute = (_read_marker(pkg_dir) or {}).get("compute")
        _install_wheels(pkg_dir, variant, repair=True)
        _write_marker(pkg_dir, variant, py_tag, compute)
        return
    print("SmartCV first-time setup: installing PaddlePaddle (once, large download).")
    print(f"GPU: {gpu.reason}")
    if gpu.kind == "nvidia" and variant == "cpu":
        print("The GPU version does not support this graphics card. OCR will use the CPU.")
    print(f"Selected: {_project_for(variant)} {PADDLE_VERSION} ({variant})")
    staging = pkg_dir.parent / "paddle.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        _install_wheels(staging, variant)
        _write_marker(staging, variant, py_tag, gpu.compute)
        if pkg_dir.exists():
            shutil.rmtree(pkg_dir)
        staging.rename(pkg_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print("PaddlePaddle setup done.")


def _wheel_tags() -> tuple[str, str]:
    impl = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if sys.platform == "win32":
        plat = "win_amd64"
    elif sys.platform == "darwin":
        plat = "arm64" if os.uname().machine == "arm64" else "x86_64"
    else:
        machine = os.uname().machine
        plat = "aarch64" if machine in ("aarch64", "arm64") else "x86_64"
    return impl, plat


# Cached packaging.tags.sys_tags() for this interpreter.
_COMPAT_TAGS: set | None = None


def _compatible_tags() -> set:
    global _COMPAT_TAGS
    if _COMPAT_TAGS is None:
        from packaging.tags import sys_tags
        _COMPAT_TAGS = set(sys_tags())
    return _COMPAT_TAGS


def _compat(filename: str) -> bool:
    """True when this interpreter can install the wheel.

    abi3 wheels are tagged with the oldest CPython they support (cp38, cp310),
    not the running version. An exact cp312 match misses safetensors>=0.6.
    """
    from packaging.utils import parse_wheel_filename
    name = unquote(filename.split("?")[0].split("/")[-1])
    if not name.endswith(".whl"):
        return False
    try:
        _n, _v, _b, tags = parse_wheel_filename(name)
    except Exception:
        return False
    return bool(set(tags) & _compatible_tags())


def _pep503_name(project: str) -> str:
    return re.sub(r"[-_.]+", "-", project).lower()


def _list_files(index_url: str, project: str) -> list[dict]:
    url = f"{index_url.rstrip('/')}/{_pep503_name(project)}/"
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        raise FileNotFoundError(f"No index page for {project} at {url}")
    r.raise_for_status()
    files = []
    for m in re.finditer(r"href=(['\"]?)([^'\"\s>]+)\1", r.text, re.I):
        href = m.group(2)
        full = urljoin(url, href).split("#")[0]
        fname = unquote(full.split("?")[0].split("/")[-1])
        if fname.endswith(".whl"):
            files.append({"filename": fname, "url": full.split("?")[0]})
    if not files:
        raise FileNotFoundError(f"No wheels listed for {project} at {url}")
    return files


def _pick_from_index(
    index_url: str,
    project: str,
    version: str | None,
    specifier: str | None = None,
) -> tuple[str, str]:
    from packaging.specifiers import SpecifierSet
    from packaging.utils import parse_wheel_filename
    impl, plat = _wheel_tags()
    files = _list_files(index_url, project)
    specset = SpecifierSet(specifier) if specifier else None
    best = None
    best_ver = None
    for f in files:
        if not f.get("url"):
            continue
        fname = f["filename"]
        if not _compat(fname):
            continue
        try:
            _n, ver, _b, _t = parse_wheel_filename(
                unquote(fname.split("?")[0].split("/")[-1])
            )
        except Exception:
            continue
        if ver.is_prerelease:
            continue
        if version and ver.base_version != version:
            continue
        if specset is not None and ver not in specset:
            continue
        if best_ver is None or ver > best_ver:
            best_ver = ver
            best = f
    if best is None:
        raise FileNotFoundError(
            f"No wheel for {project} {version or specifier or ''} ({impl}, {plat}) at {index_url}"
        )
    return best["url"], best["filename"]


def _pick_wheel(
    index_url: str,
    project: str,
    version: str | None,
    specifier: str | None = None,
) -> tuple[str, str]:
    try:
        return _pick_from_index(index_url, project, version, specifier)
    except (FileNotFoundError, requests.HTTPError):
        # Paddle index only for paddlepaddle*; other deps from PyPI.
        if _pep503_name(project) in ("paddlepaddle", "paddlepaddle-gpu"):
            raise
        return _pick_from_index("https://pypi.org/simple", project, version, specifier)


def _download(url: str, dest: Path) -> None:
    print(f"Downloading {dest.name} ...")
    with requests.get(url, stream=True, timeout=(30, 120)) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        last_print = 0
        with open(dest, "wb") as out:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                out.write(chunk)
                done += len(chunk)
                if total and done - last_print > 32 * 1024 * 1024:
                    last_print = done
                    print(f"  {done / (1024 ** 3):.2f}/{total / (1024 ** 3):.2f} GB")
    print(f"  saved {dest.name}")


def _extract_wheel(whl: Path, target: Path) -> str:
    metadata = ""
    with zipfile.ZipFile(whl) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.endswith("/") or ".." in Path(name).parts:
                continue
            out_name = name
            marker = ".data/purelib/"
            if marker in name:
                out_name = name.split(marker, 1)[1]
            elif ".data/" in name:
                continue
            dest = target / out_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if name.endswith(".dist-info/METADATA"):
                metadata = (target / out_name).read_text(encoding="utf-8", errors="replace")
    return metadata


def _requires(metadata: str) -> list[tuple[str, str | None]]:
    from packaging.requirements import Requirement
    out: list[tuple[str, str | None]] = []
    for line in metadata.splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        raw = line.split(":", 1)[1].strip()
        try:
            req = Requirement(raw)
        except Exception:
            continue
        if req.marker and not req.marker.evaluate():
            continue
        name = req.name.lower().replace("_", "-")
        if name in SKIP_DEPS:
            continue
        spec = str(req.specifier) if req.specifier else None
        out.append((req.name, spec))
    return out


def _dists(pkg_dir: Path) -> dict[str, tuple[Path, str]]:
    found: dict[str, tuple[Path, str]] = {}
    for meta in pkg_dir.glob("*.dist-info/METADATA"):
        name = version = ""
        try:
            text = meta.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("Name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("Version:"):
                version = line.split(":", 1)[1].strip()
            if name and version:
                break
        if name and version:
            found[_pep503_name(name)] = (meta.parent, version)
    return found


def _project_ok(
    pkg_dir: Path,
    project: str,
    version: str | None,
    specifier: str | None,
) -> tuple[bool, str]:
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
    dists = _dists(pkg_dir)
    hit = dists.get(_pep503_name(project))
    if not hit:
        return False, ""
    dist_info, ver_s = hit
    meta_path = dist_info / "METADATA"
    try:
        meta = meta_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, ""
    try:
        ver = Version(ver_s)
    except Exception:
        return False, meta
    if ver.is_prerelease:
        return False, meta
    if version and ver.base_version != version:
        return False, meta
    if specifier:
        try:
            if ver not in SpecifierSet(specifier):
                return False, meta
        except Exception:
            return False, meta
    return True, meta


def _wipe_project(pkg_dir: Path, project: str) -> None:
    key = _pep503_name(project)
    dists = _dists(pkg_dir)
    hit = dists.get(key)
    if hit:
        dist_info, _ver = hit
        record = dist_info / "RECORD"
        if record.is_file():
            try:
                for line in record.read_text(encoding="utf-8", errors="replace").splitlines():
                    rel = line.split(",", 1)[0].strip()
                    if not rel or rel.endswith("/"):
                        continue
                    dest = (pkg_dir / rel).resolve()
                    if pkg_dir.resolve() not in dest.parents and dest != pkg_dir.resolve():
                        continue
                    if dest.is_file():
                        dest.unlink(missing_ok=True)
            except OSError:
                pass
        shutil.rmtree(dist_info, ignore_errors=True)
    if key in ("paddlepaddle", "paddlepaddle-gpu"):
        shutil.rmtree(pkg_dir / "paddle", ignore_errors=True)
    for child in list(pkg_dir.iterdir()):
        if not child.is_dir():
            continue
        if _pep503_name(child.name) == key:
            shutil.rmtree(child, ignore_errors=True)


def _install_wheels(target: Path, variant: str, repair: bool = False) -> None:
    index = _index_for(variant)
    downloads = target / "_wheels"
    downloads.mkdir(exist_ok=True)
    seen = {n.lower().replace("_", "-") for n in SKIP_DEPS}
    project = _project_for(variant)
    queue: list[tuple[str, str | None, str | None]] = [
        (project, PADDLE_VERSION, None),
    ]
    while queue:
        proj, version, specifier = queue.pop(0)
        key = proj.lower().replace("_", "-")
        if key in seen:
            continue
        seen.add(key)
        ok, meta = _project_ok(target, proj, version, specifier)
        if ok:
            for dep, spec in _requires(meta):
                dkey = dep.lower().replace("_", "-")
                if dkey not in seen:
                    queue.append((dep, None, spec))
            continue
        if repair:
            print(f"Repairing {proj} ({specifier or version or 'latest'})")
        url, fname = _pick_wheel(
            index if key in ("paddlepaddle", "paddlepaddle-gpu") else "https://pypi.org/simple",
            proj, version, specifier,
        )
        whl = downloads / unquote(fname.split("?")[0].split("/")[-1])
        _wipe_project(target, proj)
        _download(url, whl)
        meta = _extract_wheel(whl, target)
        for dep, spec in _requires(meta):
            dkey = dep.lower().replace("_", "-")
            if dkey not in seen:
                queue.append((dep, None, spec))
    shutil.rmtree(downloads, ignore_errors=True)


def _activate(pkg_dir: Path) -> None:
    path = str(pkg_dir)
    if path not in sys.path:
        sys.path.insert(0, path)
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        added = set()
        for pattern in ("paddle/libs", "paddle/**/libs", "nvidia/*/bin", "nvidia/**/bin"):
            for folder in pkg_dir.glob(pattern):
                if folder.is_dir() and folder not in added:
                    os.add_dll_directory(str(folder))
                    added.add(folder)
        if added:
            os.environ["PATH"] = os.pathsep.join(
                [str(p) for p in added] + [os.environ.get("PATH", "")]
            )


def _stub_removed_setuptools() -> None:
    """Paddle subclasses setuptools commands while importing.

    setuptools 80.3 dropped easy_install. Those commands only run for custom
    ops, which OCR does not compile. A stand-in lets import paddle finish
    when the frozen setuptools no longer ships the module.
    """
    import importlib
    import types

    class _Cmd:
        def __init__(self, *args, **kwargs):
            pass

        def initialize_options(self):
            pass

        def finalize_options(self):
            pass

        def run(self, *args, **kwargs):
            pass

    modules = {
        "setuptools.command.easy_install": {"easy_install": _Cmd},
        "setuptools.command.build_ext": {"build_ext": _Cmd},
        "setuptools.command.install": {"install": _Cmd},
        "distutils.command.build": {"build": _Cmd},
    }
    for name, attrs in modules.items():
        try:
            importlib.import_module(name)
            continue
        except ModuleNotFoundError:
            pass
        parent_name, _, child = name.rpartition(".")
        try:
            parent = importlib.import_module(parent_name)
        except ModuleNotFoundError:
            continue
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod
        setattr(parent, child, mod)


def _verify(variant: str) -> None:
    _stub_removed_setuptools()
    import paddle
    cuda = bool(paddle.device.is_compiled_with_cuda())
    print(f"PaddlePaddle {paddle.__version__}  CUDA compiled: {cuda}")
    if variant == "cu126" and not cuda:
        print("CUDA wheel loaded but GPU not usable. OCR will use CPU.")
