import numpy as np
from PIL import Image
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_stage2_metadata_building_crops import _load_mask_gray
from scripts.build_stage2_intact_metadata import resolve_mask_name
from scripts.build_xbd_building_masks import _draw_polygon_mask, _parse_polygon_wkt


def test_parse_polygon_wkt_basic():
    rings = _parse_polygon_wkt("POLYGON ((1 1, 5 1, 5 5, 1 5, 1 1))")
    assert len(rings) == 1
    assert len(rings[0]) == 4


def test_draw_instance_id_mask_and_reload(tmp_path):
    polygons = [
        [[(1, 1), (4, 1), (4, 4), (1, 4)]],
        [[(6, 6), (9, 6), (9, 9), (6, 9)]],
    ]
    img = _draw_polygon_mask(polygons, width=12, height=12, mask_mode="instance_id")
    path = tmp_path / "mask.png"
    img.save(path)

    arr = _load_mask_gray(path, (12, 12))
    uniq = set(np.unique(arr).tolist())
    assert {0, 1, 2}.issubset(uniq)


def test_draw_binary_mask():
    polygons = [
        [[(1, 1), (4, 1), (4, 4), (1, 4)]],
    ]
    img = _draw_polygon_mask(polygons, width=8, height=8, mask_mode="binary")
    arr = np.asarray(img)
    assert set(np.unique(arr).tolist()) <= {0, 255}


def test_intact_metadata_resolves_instance_crop_mask(tmp_path):
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    mask_path = mask_dir / "scene__bldg_00001_mask.png"
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8), mode="L").save(mask_path)

    got = resolve_mask_name(mask_dir, "scene__bldg_00001_pre_disaster", "_pre_disaster")
    assert got == "scene__bldg_00001_mask.png"
