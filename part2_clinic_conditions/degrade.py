"""Person 2: prepare PALM views and simulate bad capture conditions.

Every condition changes ONE thing, at 4 severity levels (level 0 = clean baseline).
All randomness is seeded, so every model sees exactly the same degraded images.

    views   : how many of the 7 cameras are used       7 / 5 / 3 / 2
    dark    : light level; the phone brightens it back,  1 / 0.3 / 0.1 / 0.03
              so what we see is amplified sensor noise
    blur    : motion blur length, in pixels at 518 px    0 / 5 / 10 / 20
    cheap   : low resolution + strong JPEG               518 / 256 / 160 / 96 px
    bg      : background                                 original / white / clutter

Usage (as a module):
    views, masks, cam_idx = load_views(scan_dir)              # square crops, 518x518
    imgs, cam_idx = apply_condition(views, cam_idx, "dark", level=2, seed=0)
"""
import json, os
import cv2
import numpy as np

SIZE = 518                     # model input size (VGGT uses 518, DA3 resizes to 504)
CAMS = [f"MCU_0{i}" for i in range(1, 8)]

CONDITIONS = {
    "views": [7, 5, 3, 2],
    "dark":  [1.0, 0.3, 0.1, 0.03],
    "blur":  [0, 5, 10, 20],
    "cheap": [518, 256, 160, 96],
    "bg":    ["original", "white", "clutter"],
}
# which cameras to keep for the "views" condition (spread around the hand; MCU_04 = front)
VIEW_SETS = {7: [0, 1, 2, 3, 4, 5, 6], 5: [0, 1, 3, 5, 6], 3: [0, 3, 6], 2: [0, 6]}


def load_views(scan_dir, margin=0.15, centre="hand"):
    """Crop each view to a square CENTRED ON THE PRINCIPAL POINT that still contains the
    whole hand mask, resize to SIZE. Keeping the principal point in the middle matters:
    the models assume it is there, and an off-centre crop looks like a tilted camera.
    Returns images [7,S,S,3] uint8 RGB, masks [7,S,S] bool, camera indices."""
    K = np.load(os.path.join(scan_dir, "cameras.npz"))["K"]
    imgs, masks = [], []
    for ci, c in enumerate(CAMS):
        im = cv2.cvtColor(cv2.imread(os.path.join(scan_dir, "images", c + ".jpg")), cv2.COLOR_BGR2RGB)
        mk = cv2.imread(os.path.join(scan_dir, "masks", c + ".png"), 0) > 127
        ys, xs = np.nonzero(mk)
        if centre == "pp":      # principal point stays in the middle, hand gets small
            cx, cy = K[ci, 0, 2], K[ci, 1, 2]
            half = max(cy - ys.min(), ys.max() - cy, cx - xs.min(), xs.max() - cx) * (1 + margin)
        else:                   # "hand": hand fills the frame, like a phone close to the limb
            cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
            half = max(ys.max() - ys.min(), xs.max() - xs.min()) * (0.5 + margin)
        p = int(half) + 1                       # pad so the square never leaves the frame
        im = np.pad(im, ((p, p), (p, p), (0, 0)))
        mk = np.pad(mk, p)
        y0, y1 = int(cy - half) + p, int(cy + half) + p
        x0, x1 = int(cx - half) + p, int(cx + half) + p
        imgs.append(cv2.resize(im[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(mk[y0:y1, x0:x1].astype(np.uint8), (SIZE, SIZE),
                                interpolation=cv2.INTER_NEAREST) > 0)
    return np.stack(imgs), np.stack(masks), list(range(7))


# ---------------------------------------------------------------- degradations
def _dark(img, light, rng):
    """Less light -> fewer photons -> the phone brightens the picture and noise shows.
    Simple shot + read noise model in linear space, then auto-exposure back to normal."""
    if light >= 1:
        return img
    lin = (img / 255.0) ** 2.2
    full_well = 2000.0                      # photons at white for normal light
    photons = rng.poisson(lin * light * full_well).astype(np.float64)
    photons += rng.normal(0, 3.0, img.shape)  # read noise (photons)
    lin = np.clip(photons / (light * full_well), 0, 1)
    return (lin ** (1 / 2.2) * 255).round().astype(np.uint8)


def _blur(img, length, rng):
    """Linear motion blur with a random direction (camera shake)."""
    if length <= 0:
        return img
    k = np.zeros((length * 2 + 1,) * 2, np.float32)
    ang = rng.uniform(0, np.pi)
    c = length
    for t in np.linspace(-length / 2, length / 2, length * 4):
        k[int(round(c + t * np.sin(ang))), int(round(c + t * np.cos(ang)))] = 1
    return cv2.filter2D(img, -1, k / k.sum(), borderType=cv2.BORDER_REFLECT)


def _cheap(img, res):
    """Small sensor / heavy compression: downscale, JPEG, upscale back to model size."""
    if res >= SIZE:
        return img
    q = int(np.interp(res, [96, 256], [25, 60]))
    small = cv2.resize(img, (res, res), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    small = cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2RGB)
    return cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def _background(img, mask, mode, rng):
    if mode == "original":
        return img
    if mode == "white":
        bg = np.full_like(img, 255)
    else:  # clutter: random coloured rectangles, like a messy room
        bg = np.full_like(img, 128)
        for _ in range(40):
            x0, y0 = rng.integers(0, SIZE, 2)
            w, h = rng.integers(20, 160, 2)
            cv2.rectangle(bg, (int(x0), int(y0)), (int(x0 + w), int(y0 + h)),
                          tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    m = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)[..., None]
    return (img * m + bg * (1 - m)).astype(np.uint8)


def apply_condition(images, masks, condition, level, seed=0):
    """Return (degraded images, kept camera indices). `level` indexes CONDITIONS[condition]."""
    value = CONDITIONS[condition][level]
    rng = np.random.default_rng(seed)
    if condition == "views":
        idx = VIEW_SETS[value]
        return images[idx].copy(), idx
    out = []
    for i, im in enumerate(images):
        if condition == "dark":
            out.append(_dark(im, value, rng))
        elif condition == "blur":
            out.append(_blur(im, value, rng))
        elif condition == "cheap":
            out.append(_cheap(im, value))
        elif condition == "bg":
            out.append(_background(im, masks[i], value, rng))
        else:
            raise ValueError(condition)
    return np.stack(out), list(range(len(images)))


if __name__ == "__main__":
    # Make a contact sheet: one view, every condition x level -> check by eye.
    import sys
    scan = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/task3_data/palm/scans/0041_38")
    out = sys.argv[2] if len(sys.argv) > 2 else "conditions_sheet.jpg"
    ims, mks, _ = load_views(scan)
    rows = []
    for cond in ["dark", "blur", "cheap", "bg"]:
        row = []
        for lv in range(len(CONDITIONS[cond])):
            d, _ = apply_condition(ims, mks, cond, lv)
            t = cv2.resize(d[3], (256, 256))
            cv2.putText(t, f"{cond} {CONDITIONS[cond][lv]}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            row.append(t)
        while len(row) < 4:
            row.append(np.zeros_like(row[0]))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    vrow = [cv2.resize(ims[i], (146, 146)) for i in range(7)]
    sheet = np.vstack([np.pad(np.hstack(vrow), ((0, 0), (0, 1024 - 146 * 7), (0, 0))), sheet])
    cv2.imwrite(out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("wrote", out)
