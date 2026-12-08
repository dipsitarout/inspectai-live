import json

import numpy as np
import pytest

from src.data_loader import DatasetError, discover_test_case, load_color, parse_component_json, validate_pair


def test_parse_json_valid(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"x.bmp": [{"NodeId": 0, "Name": "n1", "StencilValue": 3}]}))
    key, specs = parse_component_json(p)
    assert key == "x.bmp"
    assert specs[0].stencil == 3 and specs[0].name == "n1"


def test_parse_json_rejects_duplicates(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"k": [{"Name": "a", "StencilValue": 1}, {"Name": "b", "StencilValue": 1}]}))
    with pytest.raises(DatasetError, match="duplicate"):
        parse_component_json(p)


def test_parse_json_rejects_malformed(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"k": [{"Name": "a"}]}))
    with pytest.raises(DatasetError, match="malformed"):
        parse_component_json(p)
    p.write_text("{not json")
    with pytest.raises(DatasetError, match="Invalid JSON"):
        parse_component_json(p)


def test_discovery_handles_json_key_mismatch(synthetic_case):
    tc = discover_test_case(synthetic_case)
    assert tc.mask_path.name == "Mask_00_00.bmp"
    assert tc.json_mask_key == "0000_00.bmp"
    assert any("does not match" in w for w in tc.warnings)
    assert len(tc.components) == 5
    assert tc.baseline_real.name == "BG_00.png"


def test_discovery_missing_files(tmp_path):
    with pytest.raises(DatasetError):
        discover_test_case(tmp_path)


def test_load_color_drops_alpha(tmp_path):
    import cv2

    img = np.zeros((10, 12, 4), np.uint8)
    img[..., 3] = 255
    cv2.imwrite(str(tmp_path / "x.png"), img)
    out = load_color(tmp_path / "x.png")
    assert out.shape == (10, 12, 3)
    if out.flags.writeable:
        out[...] = 99  # mutating a returned image must never corrupt the cache
    assert load_color(tmp_path / "x.png").max() == 0


def test_validate_pair_reports_size_mismatch():
    a = np.zeros((10, 10, 3), np.uint8)
    b = np.zeros((12, 10, 3), np.uint8)
    issues = validate_pair(a, b, np.zeros((10, 10), np.uint8))
    assert any("differs" in i for i in issues)
