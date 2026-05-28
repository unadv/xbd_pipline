import math

import numpy as np

from scripts.eval_stage2_quality import _align_to_reference
from scripts.eval_stage2_quality import _masked_l1
from scripts.eval_stage2_quality import _masked_psnr
from scripts.eval_stage2_quality import _masked_ssim
from scripts.eval_inpaint_outputs import _mmd2_rbf


def test_masked_metrics_identity():
    img = np.full((16, 16, 3), 0.5, dtype=np.float32)
    mask = np.ones((16, 16), dtype=bool)

    psnr = _masked_psnr(img, img, mask)
    ssim = _masked_ssim(img, img, mask)
    l1 = _masked_l1(img, img, mask)

    assert psnr >= 99.0
    assert abs(ssim - 1.0) < 1e-6
    assert abs(l1) < 1e-8


def test_masked_metrics_empty_mask():
    a = np.zeros((16, 16, 3), dtype=np.float32)
    b = np.ones((16, 16, 3), dtype=np.float32)
    mask = np.zeros((16, 16), dtype=bool)

    assert math.isnan(_masked_psnr(a, b, mask))
    assert math.isnan(_masked_ssim(a, b, mask))
    assert math.isnan(_masked_l1(a, b, mask))


def test_align_to_reference_resizes_inputs():
    ref = np.zeros((32, 24, 3), dtype=np.float32)
    real = np.zeros((16, 16, 3), dtype=np.float32)
    pre = np.zeros((64, 64, 3), dtype=np.float32)
    mask = np.zeros((20, 20), dtype=bool)

    real_aligned, pre_aligned, mask_aligned, resized = _align_to_reference(ref, real, pre, mask)

    assert real_aligned.shape == (32, 24, 3)
    assert pre_aligned.shape == (32, 24, 3)
    assert mask_aligned.shape == (32, 24)
    assert resized is True


def test_mmd2_rbf_identity_and_shift():
    x = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)

    assert abs(_mmd2_rbf(x, x, [0.5, 1.0])) < 1e-12
    assert _mmd2_rbf(x, y, [0.5, 1.0]) > 0.0
