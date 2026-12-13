"""Class table for comma10k masks: index -> (name, RGB colour)."""
import numpy as np

CLASS_NAMES = ["road", "lane_markings", "undrivable", "movable", "my_car"]
CLASS_HEX = ["#402020", "#ff0000", "#808060", "#00ff66", "#cc00ff"]
NUM_CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = 255


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# PALETTE[i] is the RGB colour of class i, shape (5, 3), uint8.
PALETTE = np.array([hex_to_rgb(h) for h in CLASS_HEX], dtype=np.uint8)


def rgb_to_index(mask_rgb):
    """Convert an HxWx3 RGB mask to an HxW uint8 class-index mask.

    Pixels whose colour is not in the table get IGNORE_INDEX (255).
    """
    out = np.full(mask_rgb.shape[:2], IGNORE_INDEX, dtype=np.uint8)
    for idx, colour in enumerate(PALETTE):
        out[np.all(mask_rgb == colour, axis=-1)] = idx
    return out


def index_to_rgb(mask_idx):
    """Colour an HxW class-index mask. Ignored pixels are drawn black."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[:NUM_CLASSES] = PALETTE
    return lut[mask_idx]
