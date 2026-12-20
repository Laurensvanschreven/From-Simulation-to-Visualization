"""A round speedometer drawn with Pillow: black with white ticks and numbers, and a red needle, on a transparent
background, to paste over a video frame. ./run.sh brake/gauge.py 19.4 gauge.png draws one."""
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

TOP_KMH, MAJOR, MINOR = 25, 5, 1            # top of the scale; a numbered tick every MAJOR, a small one every MINOR
FROM_DEG, SWEEP_DEG = 225., 270.            # the scale starts at the lower left (0 km/h) and runs clockwise over 270
                                            # degrees to the lower right
FACE, RIM, RIM_EDGE, INK, NEEDLE = "#1b1c1f", "#0d0d0f", "#3a3b40", "#f4f4f2", "#e3261c"
SS = 3                                      # drawn this many times larger and then shrunk, for smooth edges
FONT = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


def angle(kmh):
    """The needle's angle [rad], counterclockwise from 3 o'clock."""
    return np.radians(FROM_DEG - SWEEP_DEG * np.clip(kmh, 0, TOP_KMH) / TOP_KMH)


def dial(kmh, size=300, cap_kmh=None):
    """The speedometer showing kmh, as a square RGBA image `size` pixels wide. cap_kmh (optional) marks a speed limit:
    a red mark at that speed and a thin red arc over the speeds above it."""
    n = size * SS
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c, r = n / 2, n / 2 - 2 * SS
    d.ellipse([c - r, c - r, c + r, c + r], fill=RIM)
    d.ellipse([c - .965 * r, c - .965 * r, c + .965 * r, c + .965 * r], fill=RIM_EDGE)
    face = .93 * r
    d.ellipse([c - face, c - face, c + face, c + face], fill=FACE)

    def at(a, rho):
        """The pixel at angle a [rad] and distance rho from the middle."""
        return c + rho * np.cos(a), c - rho * np.sin(a)

    for k in range(0, TOP_KMH + 1, MINOR):
        a = angle(k)
        major = k % MAJOR == 0
        d.line([at(a, .86 * r), at(a, (.70 if major else .78) * r)], fill=INK,
               width=int((.035 if major else .016) * r))
        if major:
            font = ImageFont.truetype(FONT, int(.17 * r))
            d.text(at(a, .53 * r), str(k), fill=INK, font=font, anchor="mm")
    d.text((c, c + .45 * r), "km/h", fill=INK, font=ImageFont.truetype(FONT, int(.10 * r)), anchor="mm")
    if cap_kmh is not None and cap_kmh < TOP_KMH:
        box = [c - .90 * r, c - .90 * r, c + .90 * r, c + .90 * r]
        lo, hi = -np.degrees(angle(cap_kmh)), -np.degrees(angle(TOP_KMH))      # PIL: clockwise from 3 o'clock
        d.arc(box, lo, hi + 360 if hi < lo else hi, fill=NEEDLE, width=int(.05 * r))
        a = angle(cap_kmh)
        side = np.array([np.cos(a + np.pi / 2), -np.sin(a + np.pi / 2)])
        out, inn = np.array(at(a, .97 * r)), np.array(at(a, .80 * r))
        w = .075 * r
        d.polygon([tuple(out + side * w), tuple(out - side * w), tuple(inn)], fill=NEEDLE)
    a = angle(kmh)                              # the needle, and the hub it turns on
    tip, tail = at(a, .80 * r), at(a + np.pi, .16 * r)
    side = np.array([np.cos(a + np.pi / 2), -np.sin(a + np.pi / 2)])
    base = np.array(tail)
    w = .035 * r
    d.polygon([tuple(base + side * w), tuple(base - side * w), tip], fill=NEEDLE)
    hub = .11 * r
    d.ellipse([c - hub, c - hub, c + hub, c + hub], fill=NEEDLE)
    d.ellipse([c - .035 * r, c - .035 * r, c + .035 * r, c + .035 * r], fill="#9e1a13")
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    import sys
    dial(float(sys.argv[1]) if len(sys.argv) > 1 else 19.4).save(sys.argv[2] if len(sys.argv) > 2 else "gauge.png")
