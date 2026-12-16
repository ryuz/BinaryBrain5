# --------------------------------------------------------------------------
#  Binary Brain  -- binary neural net framework
#
#                                Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                https://github.com/ryuz
#                                ryufuchi@gmail.com
# --------------------------------------------------------------------------

"""BinaryBrain4 helper functions written in Python (loaded by the extension)."""

import numpy as np


def make_image_tile(rows, cols, img_gen):
    """Tiles `rows` x `cols` images (`[c, h, w]` or `[h, w]`) from `img_gen`."""

    def row(cols):
        img = np.asarray(next(img_gen))
        for _ in range(1, cols):
            img = np.concatenate((img, np.asarray(next(img_gen))), axis=img.ndim - 1)
        return img

    img = row(cols)
    for _ in range(1, rows):
        img = np.concatenate((img, row(cols)), axis=img.ndim - 2)
    return img


def write_ppm(fname, img):
    """Writes a `[c, h, w]` (c >= 3, or 1) or `[h, w]` image as text PPM (P3)."""
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[0] == 1:
        img = np.tile(img, (3, 1, 1))
    elif img.ndim == 2:
        img = np.stack((img, img, img))
    if not (img.ndim == 3 and img.shape[0] >= 3):
        raise ValueError("write_ppm: the image must be [c, h, w] (c = 1 or >= 3) or [h, w]")
    with open(fname, "w") as f:
        f.write("P3\n")
        f.write("%d %d\n" % (img.shape[2], img.shape[1]))
        f.write("255\n")
        for v in img[:3].transpose(1, 2, 0).reshape(-1, 3):
            f.write("%d %d %d\n" % (v[0], v[1], v[2]))
