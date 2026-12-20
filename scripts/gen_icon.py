#!/usr/bin/env python3
"""Generates the rust-harness app icon (pure stdlib).

Design: dark obsidian rounded square, thin border, cyan terminal chevron '>',
amber underscore bar. Supersampled 4x for anti-aliasing, downscaled to
256/64/48/32/16 and packed into a single multi-size .ico (PNG entry for 256,
BMP/DIB entries for the rest, per Windows icon conventions).
"""
import struct
import zlib
from pathlib import Path

SS = 3          # supersampling factor (768 divides 256/64/48/32/16 exactly)
BASE = 256      # final base size
BIG = BASE * SS

# palette (sRGB 0-1 floats)
BG = (0.051, 0.051, 0.090)       # obsidian #0D0D17
BG_HI = (0.090, 0.090, 0.145)    # subtle top-left light
BORDER = (0.200, 0.220, 0.310)
CYAN = (0.208, 0.816, 0.922)     # #35D0EB
AMBER = (0.941, 0.784, 0.118)    # #F0C81E


def lerp(a, b, t):
    return a + (b - a) * t


def in_rounded_rect(px, py, x0, y0, x1, y1, r):
    if px < x0 or px > x1 or py < y0 or py > y1:
        return False
    cx = min(max(px, x0 + r), x1 - r)
    cy = min(max(py, y0 + r), y1 - r)
    return (px - cx) ** 2 + (py - cy) ** 2 <= r * r


def seg_dist(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    denom = abx * abx + aby * aby
    t = 0.0 if denom == 0 else max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
    dx, dy = apx - t * abx, apy - t * aby
    return (dx * dx + dy * dy) ** 0.5


def shade(x, y):
    """Color for a supersampled pixel; returns (r, g, b, a) floats 0-1."""
    u, v = x / BIG, y / BIG
    m = 10.0 / BASE  # margin in unit coords
    r_outer = 56.0 / BASE
    if not in_rounded_rect(u, v, m, m, 1 - m, 1 - m, r_outer):
        return (0, 0, 0, 0)
    # vertical-ish gradient background (top-left lighter)
    g = 1.0 - (u * 0.35 + v * 0.65)
    bg = tuple(lerp(BG[i], BG_HI[i], 0.55 * g) for i in range(3))
    col = list(bg) + [1.0]
    # thin border
    bi = 2.4 / BASE
    inside = in_rounded_rect(u, v, m + bi, m + bi, 1 - m - bi, 1 - m - bi, r_outer - bi)
    if not inside:
        col = list(BORDER) + [1.0]
    # chevron '>' — two thick strokes meeting at a point
    cw = 26.0 / BASE   # stroke width
    ax, ay = 0.245, 0.255
    bx, by = 0.415, 0.500
    cx2, cy2 = 0.245, 0.745
    d1 = seg_dist(u, v, ax, ay, bx, by)
    d2 = seg_dist(u, v, bx, by, cx2, cy2)
    # round the joint
    joint = ((u - bx) ** 2 + (v - by) ** 2) ** 0.5
    if min(d1, d2, joint) <= cw / 2:
        col = list(CYAN) + [1.0]
    # underscore bar (amber), aligned under the chevron mouth
    ux0, uy0, ux1, uy1 = 0.470, 0.665, 0.760, 0.745
    ur = 16.0 / BASE
    if in_rounded_rect(u, v, ux0, uy0, ux1, uy1, ur):
        col = list(AMBER) + [1.0]
    return col


def render2():
    rows = []
    for y in range(BIG):
        row = bytearray(BIG * 4)
        sy = y + 0.5
        for x in range(BIG):
            sx = x + 0.5
            acc = [0.0, 0.0, 0.0, 0.0]
            for ox, oy in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)):
                # shade() normalizes by BIG itself: pass supersampled coords as-is
                # (multiplying by SS made u sweep 0..SS and squeezed the whole
                # design into the top-left quarter of the canvas).
                c = shade(sx + ox, sy + oy)
                for i in range(4):
                    acc[i] += c[i]
            row[x * 4 + 0] = int(round(acc[0] / 4 * 255))
            row[x * 4 + 1] = int(round(acc[1] / 4 * 255))
            row[x * 4 + 2] = int(round(acc[2] / 4 * 255))
            row[x * 4 + 3] = int(round(acc[3] / 4 * 255))
        rows.append(bytes(row))
    return rows


def downscale(rows, size):
    """Area-average downscale from `len(rows)` RGBA rows to `size`."""
    factor = len(rows) // size
    if factor == 0 or len(rows) % size != 0:
        raise ValueError(f"cannot downscale {len(rows)} rows to {size}")
    out = []
    for y in range(size):
        row = bytearray(size * 4)
        for x in range(size):
            r = g = b = a = 0
            for dy in range(factor):
                src = rows[y * factor + dy]
                for dx in range(factor):
                    o = (x * factor + dx) * 4
                    a8 = src[o + 3]
                    r += src[o + 0] * a8
                    g += src[o + 1] * a8
                    b += src[o + 2] * a8
                    a += a8
            n = factor * factor
            if a == 0:
                row[x * 4:x * 4 + 4] = b"\x00\x00\x00\x00"
            else:
                row[x * 4 + 0] = min(255, r // a)
                row[x * 4 + 1] = min(255, g // a)
                row[x * 4 + 2] = min(255, b // a)
                row[x * 4 + 3] = a // n
        out.append(bytes(row))
    return out


def png_bytes(rows, size):
    def chunk(typ, data):
        c = struct.pack(">I", len(data)) + typ + data
        return c + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + r for r in rows)
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def dib_bytes(rows, size):
    """32bpp BGRA DIB + 1bpp AND mask, bottom-up (ICO BMP entry).

    AND-mask convention: a set bit marks a fully transparent pixel. With a
    32bpp entry the alpha channel carries the real shape, so the mask must be
    0 wherever the pixel is meant to be visible (an inverted mask makes
    renderers such as CreateIconFromResourceEx paint the icon blank).
    """
    xor = bytearray()
    for row in reversed(rows):
        for x in range(size):
            o = x * 4
            xor += bytes((row[o + 2], row[o + 1], row[o + 0], row[o + 3]))
    mask_stride = ((size + 31) // 32) * 4
    and_mask = bytearray()
    for y in reversed(range(size)):
        line = bytearray(mask_stride)
        row = rows[y]
        for x in range(size):
            if row[x * 4 + 3] == 0:
                line[x >> 3] |= 0x80 >> (x & 7)
        and_mask += line
    header = struct.pack(
        "<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0,
        len(xor) + len(and_mask), 0, 0, 0, 0,
    )
    return header + bytes(xor) + bytes(and_mask)


def main():
    out_dir = Path(__file__).resolve().parent.parent / "crates" / "harness-app" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"rendering {BIG}px supersampled...")
    rows_ss = render2()                      # 1024x1024 RGBA rows
    rows256 = downscale(rows_ss, 256)
    (out_dir / "icon-256.png").write_bytes(png_bytes(rows256, 256))
    sizes = [64, 48, 32, 16]
    entries = [(256, png_bytes(rows256, 256))] + [
        (s, dib_bytes(downscale(rows_ss, s), s)) for s in sizes
    ]
    ico = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    body = b""
    for size, data in entries:
        b = size if size < 256 else 0
        ico += struct.pack("<BBBBHHII", b, b, 0, 0, 1, 32, len(data), offset)
        body += data
        offset += len(data)
    (out_dir / "app_icon.ico").write_bytes(ico + body)
    print("written:", out_dir / "icon-256.png", "and", out_dir / "app_icon.ico")


if __name__ == "__main__":
    main()
