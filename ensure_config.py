from __future__ import annotations

import configparser
import locale
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

SETUP_SECTION = "settings"
SETUP_DONE_KEY = "capture_setup_done"
VALID_MODES = ("obs", "game")
SECTION_PATTERN = re.compile(r"\[(.+)\]")


def resolve_paths() -> tuple[Path, Path]:
    if getattr(sys, "frozen", False):
        config_dir = Path(sys.executable).resolve().parent
        return config_dir, config_dir / "config.ini.example"
    return Path.cwd(), Path(__file__).resolve().parent / "config.ini.example"


def run_first_time_setup() -> None:
    config_dir, example = resolve_paths()
    os.chdir(config_dir)
    path = config_dir / "config.ini"
    if not path.is_file():
        if not example.is_file():
            _stop(f"Missing config file: {path}")
        shutil.copyfile(example, path)
    try:
        from required_config import REQUIRED_CONFIG
    except ModuleNotFoundError:
        return
    ensure_config(REQUIRED_CONFIG, path)


def ensure_config(required: list[dict], path: Path, ask=input) -> None:
    path = Path(path)
    _normalize_encoding(path)
    parser = configparser.RawConfigParser()
    parser.read(path, encoding="utf-8")
    first_run = _get(parser, SETUP_SECTION, SETUP_DONE_KEY).lower() != "true"
    if first_run and _unescape_percents(path):
        parser.read(path, encoding="utf-8")
    answered = wrote = False

    for item in required:
        section, key = item["section"], item["key"]
        when = item.get("when")
        if when and _get(parser, when["section"], when["key"]) != when["equals"]:
            continue
        current = _get(parser, section, key)
        usable = _is_usable(item, current)
        if usable and (item.get("ask") != "once" or not first_run):
            continue
        if not current and item.get("default"):
            _save(parser, path, section, key, item["default"])
            continue
        try:
            value = _ask_item(item, current, ask)
        except EOFError:
            if usable:
                continue
            _stop(f"Missing required setting: [{section}] {key}. Set it in {path} and rerun.")
        answered = True
        if value != current:
            try:
                _save(parser, path, section, key, value)
            except OSError as error:
                _stop(f"Could not save your answer to {path}: {error}")
            wrote = True

    mode = _get(parser, "settings", "capture_mode")
    if mode not in VALID_MODES:
        _stop(f"Unknown capture_mode: {mode!r}. Set it to obs or game in {path}.")
    if first_run and answered:
        try:
            _save(parser, path, SETUP_SECTION, SETUP_DONE_KEY, "true")
        except OSError as error:
            print(f"Could not update {path}, so this will be asked again next time: {error}")
    if wrote:
        print(f"Saved to {path}.")


def _stop(message: str) -> None:
    print(message)
    if getattr(sys, "frozen", False):
        try:
            input("Press Enter to close...")
        except EOFError:
            pass
    raise SystemExit(1)


def _is_usable(item: dict, value: str) -> bool:
    if item.get("kind") == "choice":
        return value in [choice["value"] for choice in item["choices"]]
    return bool(value)


def _unescape_percents(path: Path) -> bool:
    text = _read_text(path)
    lines = [
        line if line.lstrip()[:1] in (";", "#") else line.replace("%%", "%")
        for line in text.split("\n")
    ]
    updated = "\n".join(lines)
    if updated == text:
        return False
    _write_text(path, updated)
    return True


def _get(parser, section: str, key: str) -> str:
    return parser.get(section, key, fallback="").strip()


def _ask_item(item: dict, current: str, ask) -> str:
    prompt = item["prompt"]
    if item.get("kind") == "choice":
        return _ask_choice(prompt, item["choices"], current, ask)
    prompt = prompt.rstrip(": ") + ": "
    while True:
        value = ask(prompt).strip()
        if value:
            return value


def _ask_choice(prompt: str, choices: list[dict], current: str, ask) -> str:
    answers = {}
    default = None
    print(prompt)
    for number, choice in enumerate(choices, 1):
        value = choice["value"]
        answers.update({str(number): value, value.lower(): value, choice["label"].lower(): value})
        if value == current.lower():
            default = choice
        print(f"  {number}) {choice['label']}")
    hint = f"Enter a number [{default['label']}]: " if default else "Enter a number: "
    while True:
        answer = ask(hint).strip().lower()
        if not answer and default:
            return default["value"]
        if answer in answers:
            return answers[answer]


def _save(parser, path: Path, section: str, key: str, value: str) -> None:
    _write_text(path, set_ini_value(_read_text(path), section, key, value))
    if not parser.has_section(section):
        parser.add_section(section)
    parser.set(section, key, value)


def set_ini_value(text: str, section: str, key: str, value: str) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.replace("\r\n", "\n").removesuffix("\n").split("\n")
    assignment = f"{key} = {value}"
    key_pattern = re.compile(rf"\s*{re.escape(key)}\s*[=:]", re.IGNORECASE)
    insert_at = None
    current_section = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        header = SECTION_PATTERN.match(stripped)
        if header:
            current_section = header.group(1)
        if current_section != section or not stripped or stripped[0] in ";#":
            continue
        if key_pattern.match(line):
            lines[i] = assignment
            break
        insert_at = i + 1
    else:
        if insert_at is None:
            lines += ["", f"[{section}]", assignment]
        else:
            lines.insert(insert_at, assignment)
    return newline.join(lines) + newline


def _normalize_encoding(path: Path) -> None:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode(locale.getpreferredencoding(False), errors="replace")
    if text.encode("utf-8") != raw:
        _write_text(path, text)


def _read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _write_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".config.ini.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
