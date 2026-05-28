import numpy as np
from PIL import Image


def _binarize(mask):
    x = np.array(mask.convert("L"))
    y = np.where(x > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(y)


def test_mask_binary():
    m = Image.fromarray(np.array([[0, 2], [127, 255]], dtype=np.uint8), mode="L")
    b = np.array(_binarize(m))
    assert set(np.unique(b).tolist()) <= {0, 255}

