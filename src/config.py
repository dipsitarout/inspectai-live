"""Central, configurable parameters for the InspectAI pipeline.

Every threshold used to make a decision lives here so it can be documented,
tuned and overridden (from the dashboard or programmatically) without
touching algorithm code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "AI_sample_CAD"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"


@dataclass
class MaskConfig:
    # A connected region smaller than this fraction of the image area is
    # treated as anti-aliasing fringe, not as visible geometry.
    min_region_frac: float = 4e-6  # ~49 px at 4032x3024
    # A component is "visible" only if its largest region is at least this
    # fraction of the image area ...
    min_visible_frac: float = 1.5e-4  # ~1830 px at 4032x3024
    # ... and that region holds at least this share of the component's pixels.
    min_dominant_share: float = 0.5


@dataclass
class PreprocessConfig:
    work_scale: float = 0.5  # processing resolution relative to original
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    illumination_sigma: float = 40.0  # flat-field normalisation blur (work px)
    canny_low: int = 40
    canny_high: int = 110


@dataclass
class RegistrationConfig:
    detector: str = "SIFT"  # SIFT | AKAZE
    max_features: int = 8000
    ratio_test: float = 0.75
    ransac_reproj_px: float = 4.0  # at work scale
    min_inliers: int = 25
    # Edge-alignment score (fraction of CAD boundary pixels with a real edge
    # within `edge_tol_px`) used to compare candidate transforms.
    edge_tol_px: float = 3.0
    reliable_edge_score: float = 0.50
    degraded_edge_score: float = 0.30
    max_reliable_reproj_px: float = 3.0
    # Chamfer (edge-model) registration: domain independent, used because
    # rendered-vs-photographed appearance defeats local descriptors.
    use_chamfer: bool = True
    chamfer_points: int = 5000
    chamfer_search_frac: float = 0.15  # translation search, share of image size
    chamfer_rot_range_deg: float = 10.0
    piecewise: bool = True
    min_surface_boundary_px: int = 400


@dataclass
class DetectionConfig:
    # Local search window around the registered expected position, expressed
    # as a fraction of the component's bounding-box diagonal (min px applies).
    search_frac: float = 0.6
    search_min_px: int = 12
    search_max_px: int = 80  # work px; large panels rely on registration
    scales: tuple[float, ...] = (0.9, 0.95, 1.0, 1.05, 1.1)
    edge_tol_px: float = 2.5
    ring_px: int = 10  # width of the surrounding ring (work px)
    angular_sectors: int = 36  # for contour-completeness evidence
    min_sector_support: float = 0.5  # share of a sector's outline that must be supported
    edge_blur_sigma: float = 2.0
    orientation_bins: int = 8  # oriented chamfer matching (±1 bin accepted)
    distance_prior: float = 0.35  # penalty at the search radius (support units)
    scale_prior: float = 0.5  # penalty per unit of scale change
    move_margin: float = 0.08  # support gain required to move off expected
    # Family-consistency peers: same family, comparable projected shape.
    peer_area_ratio: tuple[float, float] = (0.4, 2.5)
    peer_aspect_ratio: tuple[float, float] = (0.67, 1.5)
    min_family_peers: int = 2
    # Boundary on the assembly's outer outline is excluded from a part's
    # evidence when at least this share of its boundary remains.
    min_exclusive_boundary: float = 0.3
    # Size measurement for the geometric inspection: scale range / step and
    # re-centring window (work px) around the located part.
    size_scale_min: float = 0.70
    size_scale_max: float = 1.40
    size_scale_step: float = 0.025
    size_recentre_px: int = 4
    # Inner-opening stage: best outline support at clearance-hole sizes
    # (<= this x CAD) inside a hexagonal fastener's expected position.
    inner_scale_max: float = 0.78
    # Shape stage (hexagon vs round outline): off by default (failed
    # calibration on the supplied photos; ~20 s extra per photo when on).
    shape_model_comparison: bool = False
    shape_tol_px: float = 1.5
    shape_orientation_bins: int = 16
    hex_spin_step_deg: float = 6.0

    @property
    def size_scales(self) -> tuple[float, ...]:
        n = int(round((self.size_scale_max - self.size_scale_min) / self.size_scale_step)) + 1
        return tuple(round(self.size_scale_min + i * self.size_scale_step, 4) for i in range(n))
    max_family_samples: int = 2500  # pooled peer pixels for the robust fit


@dataclass
class VerificationConfig:
    # Linear maps floor -> 0, reference -> 1. Derived by `python main.py
    # --calibrate` (src/calibration.py) from the calibration set only
    # (TestCase1 BG_00 + synthetic removals); see outputs/calibration/
    # calibration.json and docs/methodology.md. Rule: ref = 10th percentile of
    # present parts, floor = max of absent parts.
    edge_floor: float = 0.357  # oriented, chance-corrected edge support
    edge_ref: float = 0.531
    completeness_floor: float = 0.500  # share of angular sectors supported
    completeness_ref: float = 0.750
    peer_floor: float = 0.419  # ratio to the median of family peers
    peer_ref: float = 0.884
    # Size consistency: gain in edge support at the measured size (0.70-1.40x)
    # over CAD size. ref = 90th percentile of present calibration parts,
    # floor = minimum over synthetic empty-opening negatives (larger is worse).
    size_gain_ref: float | None = None  # None = stage disabled (set by calibration)
    size_gain_floor: float | None = None
    # Inner opening (hexagonal fasteners): support of a round outline at
    # clearance-hole size inside the part (larger is worse). ref = 90th
    # percentile of present calibration parts, floor = minimum over synthetic
    # openings that pass the earlier stages. None = disabled.
    inner_ref: float | None = None
    inner_floor: float | None = None
    # Shape stage (hexagon vs round outline). None = disabled: it did not
    # separate present heads from near-head-size openings on the calibration
    # photo (see calibration.py). Requires DetectionConfig.shape_model_comparison.
    shape_ref: float | None = None
    shape_floor: float | None = None
    # Scale range of the presence search (DetectionConfig.scales); a clear
    # outline found by the size measurement outside it is a wrong-size candidate.
    nominal_scale_range: tuple[float, float] = (0.9, 1.1)
    # Decision thresholds on the normalised score: fixed a priori (not fitted).
    present_threshold: float = 0.60
    absent_threshold: float = 0.35
    # Minimum registration reliability needed to declare ABSENT.
    min_reliability_for_absent: float = 0.6
    # Minimum share of a part's expected area that must lie inside the photo.
    min_in_frame: float = 0.6
    # Reason only (never changes the status): an UNCERTAIN part whose
    # unsupported sectors (>= this share) lie mostly (>= arc share) on one
    # contiguous arc is reported as probably occluded.
    occlusion_min_unsupported: float = 0.2
    occlusion_arc_share: float = 0.75


@dataclass
class ToleranceConfig:
    # Registered-pixel tolerances at ORIGINAL resolution. Uncalibrated: these
    # are image-space tolerances, not millimetres.
    position_tol_px: float = 40.0
    dimension_tol_pct: float = 10.0
    # Physical tolerances (mm). Used only when a reference calibration exists
    # for the photo (src/metrology.py); None = no physical tolerance set.
    position_tol_mm: float | None = None
    dimension_tol_mm: float | None = None


@dataclass
class InspectAIConfig:
    mask: MaskConfig = field(default_factory=MaskConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    tolerance: ToleranceConfig = field(default_factory=ToleranceConfig)

    def to_dict(self) -> dict:
        return asdict(self)
