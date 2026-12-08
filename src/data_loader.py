"""Dataset discovery and loading.

A *test case* is a directory containing one CAD rendering (FG_*), one
segmentation mask (Mask_*.bmp / *.bmp), one JSON stencil mapping and one or
more physical photographs (BG_*). File roles are discovered from the
directory contents; the JSON root key is never trusted to name the mask file
(TestCase2 references ``0000_00.bmp`` while the supplied file is
``Mask_00_00.bmp``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class DatasetError(RuntimeError):
    """Raised when a test case is malformed or incomplete."""


@dataclass(frozen=True)
class ComponentSpec:
    stencil: int
    name: str
    node_id: int


@dataclass
class TestCase:
    name: str
    root: Path
    cad_path: Path
    mask_path: Path
    json_path: Path
    real_paths: list[Path]
    json_mask_key: str
    components: list[ComponentSpec]
    warnings: list[str] = field(default_factory=list)

    @property
    def baseline_real(self) -> Path:
        for p in self.real_paths:
            if p.stem.upper() == "BG_00":
                return p
        return self.real_paths[0]


def _first(paths: list[Path], what: str, root: Path) -> Path:
    if not paths:
        raise DatasetError(f"No {what} found in {root}")
    return sorted(paths)[0]


def parse_component_json(path: Path) -> tuple[str, list[ComponentSpec]]:
    """Parse the stencil JSON. Returns (root key, component specs)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict) or len(data) == 0:
        raise DatasetError(f"{path}: expected a non-empty object at root")
    if len(data) > 1:
        logger.warning("%s has %d root keys; using the first", path, len(data))
    key = next(iter(data))
    entries = data[key]
    if not isinstance(entries, list):
        raise DatasetError(f"{path}: value of '{key}' must be a list")
    specs: list[ComponentSpec] = []
    seen: set[int] = set()
    for i, e in enumerate(entries):
        try:
            sv = int(e["StencilValue"])
            name = str(e["Name"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DatasetError(f"{path}: entry {i} malformed: {e!r}") from exc
        if sv in seen:
            raise DatasetError(f"{path}: duplicate StencilValue {sv}")
        seen.add(sv)
        specs.append(ComponentSpec(sv, name, int(e.get("NodeId", 0))))
    return key, specs


def discover_test_case(root: Path, name: str | None = None) -> TestCase:
    root = Path(root)
    if not root.is_dir():
        raise DatasetError(f"Test-case directory not found: {root}")
    files = [p for p in root.iterdir() if p.is_file()]
    jsons = [p for p in files if p.suffix.lower() == ".json"]
    imgs = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    masks = [p for p in imgs if p.stem.lower().startswith("mask")] or [
        p for p in imgs if p.suffix.lower() == ".bmp"
    ]
    cads = [p for p in imgs if p.stem.upper().startswith("FG")]
    reals = sorted(p for p in imgs if p.stem.upper().startswith("BG"))

    json_path = _first(jsons, "component JSON", root)
    mask_path = _first(masks, "segmentation mask", root)
    cad_path = _first(cads, "CAD rendering (FG_*)", root)
    if not reals:
        raise DatasetError(f"No physical photographs (BG_*) found in {root}")

    key, specs = parse_component_json(json_path)
    warnings: list[str] = []
    if key != mask_path.name:
        warnings.append(
            f"JSON root key '{key}' does not match mask filename "
            f"'{mask_path.name}'; mask resolved from directory contents."
        )
    return TestCase(
        name=name or root.name,
        root=root,
        cad_path=cad_path,
        mask_path=mask_path,
        json_path=json_path,
        real_paths=reals,
        json_mask_key=key,
        components=specs,
        warnings=warnings,
    )


def discover_dataset(dataset_root: Path) -> dict[str, TestCase]:
    """Find every test case under ``dataset_root`` (root + sub-directories)."""
    dataset_root = Path(dataset_root)
    cases: dict[str, TestCase] = {}
    candidates = [("TestCase1", dataset_root)] + [
        (d.name, d) for d in sorted(dataset_root.iterdir()) if d.is_dir()
    ]
    for label, d in candidates:
        try:
            cases[label] = discover_test_case(d, label)
        except DatasetError as exc:
            logger.info("Skipping %s: %s", d, exc)
    if not cases:
        raise DatasetError(f"No valid test cases found under {dataset_root}")
    return cases


@lru_cache(maxsize=6)
def _read_cached(path_str: str, mtime: float, flags: int) -> np.ndarray:
    img = cv2.imread(path_str, flags)
    if img is None:
        raise DatasetError(f"Could not decode image: {path_str}")
    img.setflags(write=False)
    return img


def load_color(path: Path) -> np.ndarray:
    """Load an image as 3-channel BGR uint8 (alpha dropped). Read-only, cached."""
    path = Path(path)
    img = _read_cached(str(path), path.stat().st_mtime, cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return np.ascontiguousarray(img[..., :3])
    return img


def load_raw(path: Path) -> np.ndarray:
    path = Path(path)
    return _read_cached(str(path), path.stat().st_mtime, cv2.IMREAD_UNCHANGED)


def validate_pair(cad: np.ndarray, real: np.ndarray, mask: np.ndarray) -> list[str]:
    """Return human-readable issues about mutually inconsistent inputs."""
    issues = []
    if cad.shape[:2] != mask.shape[:2]:
        issues.append(
            f"CAD image {cad.shape[:2]} and mask {mask.shape[:2]} differ in size"
        )
    if real.shape[:2] != cad.shape[:2]:
        issues.append(
            f"Real image {real.shape[:2]} differs from CAD {cad.shape[:2]}; "
            "registration will map between them"
        )
    return issues
