import numpy as np
import pytest

from src.config import MaskConfig
from src.data_loader import ComponentSpec
from src.mask_processor import (
    ComponentKind,
    Visibility,
    analyze_encoding,
    decode_stencil,
    extract_components,
    family_of,
    kind_of,
)


def _mask(lab):
    m = np.zeros(lab.shape + (3,), np.uint8)
    m[..., 2] = lab
    return m


def test_decode_single_channel_red():
    lab = np.zeros((20, 20), np.uint8)
    lab[2:5, 3:9] = 7
    m = _mask(lab)
    enc = analyze_encoding(m)
    assert enc.channels_used == ["R"] and enc.mode == "single:R"
    assert np.array_equal(decode_stencil(m), lab.astype(np.int32))


def test_decode_packed_rgb():
    m = np.zeros((4, 4, 3), np.uint8)
    m[0, 0] = (0, 1, 2)  # B=0, G=1, R=2 -> 2 + 256
    m[1, 1] = (1, 0, 0)  # B=1 -> 65536
    lab = decode_stencil(m)
    assert lab[0, 0] == 258 and lab[1, 1] == 65536
    assert analyze_encoding(m).mode == "packed"


def test_extract_geometry_and_visibility():
    h, w = 400, 500
    lab = np.zeros((h, w), np.uint8)
    lab[100:200, 50:150] = 1  # solid square, visible
    lab[300, 10:400:7] = 2  # isolated single pixels -> fringe only
    lab[10:12, 300:302] = 2
    cfg = MaskConfig(min_region_frac=20 / (h * w), min_visible_frac=500 / (h * w))
    specs = [ComponentSpec(1, "plate", 0), ComponentSpec(2, "nut_1", 0), ComponentSpec(3, "bolt_9", 0)]
    comps, enc, orphans = extract_components(_mask(lab), specs, cfg)
    c1, c2, c3 = comps
    assert c1.visibility is Visibility.VISIBLE
    assert c1.bbox == (50, 100, 100, 100)
    assert c1.area_px == 10000
    assert c1.centroid == pytest.approx((99.5, 149.5))
    assert c1.aspect_ratio == pytest.approx(1.0)
    assert c1.solidity == pytest.approx(1.0, abs=0.02)
    assert c2.visibility is Visibility.FRINGE_ONLY and c2.n_regions > 10
    assert c3.visibility is Visibility.EMPTY and c3.area_px == 0
    assert orphans == []


def test_orphan_stencil_reported():
    lab = np.zeros((50, 50), np.uint8)
    lab[5:20, 5:20] = 4
    comps, _, orphans = extract_components(_mask(lab), [ComponentSpec(1, "a", 0)], MaskConfig())
    assert orphans == [4]


def test_disconnected_regions_counted():
    lab = np.zeros((300, 300), np.uint8)
    lab[10:60, 10:60] = 5
    lab[200:250, 200:250] = 5
    cfg = MaskConfig(min_region_frac=10 / 90000, min_visible_frac=100 / 90000, min_dominant_share=0.4)
    (c,), _, _ = extract_components(_mask(lab), [ComponentSpec(5, "x", 0)], cfg)
    assert c.n_solid_regions == 2
    assert "disconnected" in c.notes[0]


@pytest.mark.parametrize("name,fam", [
    ("Nuts_M10_5", "nuts_m10"),
    ("Nuts_M8_1", "nuts_m8"),
    ("Large_washer-2", "large_washer"),
    ("Side cover 2", "side_cover"),
    ("hex nut style 1 gradeab_iso-7_BRep_1.019", "hex_nut_style_1_gradeab_iso_7"),
    ("Box", "box"),
])
def test_family_of(name, fam):
    assert family_of(name) == fam


def test_kind_of():
    assert kind_of("large_washer_1") is ComponentKind.WASHER
    assert kind_of("M8_nuts_3") is ComponentKind.HEX_FASTENER
    assert kind_of("Bolts_M10_1") is ComponentKind.HEX_FASTENER
    assert kind_of("side_cover") is ComponentKind.PANEL
    assert kind_of("bracket") is ComponentKind.GENERIC
