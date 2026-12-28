#!/usr/bin/env python3
"""
Generate Anomaly-grade macOS AppIcon.icns, icon_1024.png, and menu bar icons
for NoramlManga using Pillow (2x supersampled 2048 -> 1024 Lanczos).
"""

import math
import os
import subprocess
import sys
from PIL import Image, ImageChops, ImageDraw, ImageFilter

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def superellipse_points(cx, cy, rx, ry, n=5.0, steps=720):
    """Apple continuous-curvature squircle polygon points."""
    pts = []
    for i in range(steps):
        t = 2.0 * math.pi * i / steps
        ct = math.cos(t)
        st = math.sin(t)
        x = cx + rx * (abs(ct) ** (2.0 / n)) * (1 if ct >= 0 else -1)
        y = cy + ry * (abs(st) ** (2.0 / n)) * (1 if st >= 0 else -1)
        pts.append((x, y))
    return pts


def make_squircle_mask(size, cx, cy, rx, ry, n=5.0):
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(superellipse_points(cx, cy, rx, ry, n=n), fill=255)
    return mask


def vertical_gradient(size, stops):
    """Create RGBA vertical gradient across `size x size`.
    stops: list of (pos 0..1, (r, g, b, a)).
    """
    strip = Image.new("RGBA", (1, size))
    px = strip.load()
    for y in range(size):
        t = y / max(1, size - 1)
        # Find surrounding stops
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t0 <= t <= t1:
                u = (t - t0) / max(1e-9, t1 - t0)
                c = tuple(int(round(c0[k] + (c1[k] - c0[k]) * u)) for k in range(4))
                px[0, y] = c
                break
        else:
            px[0, y] = stops[-1][1]
    return strip.resize((size, size), Image.Resampling.NEAREST)


def radial_glow(size, cx, cy, radius, color_rgb, peak_alpha=255, power=1.8):
    """Smooth radial falloff glow rendered at 1/4 res and smoothly upscaled."""
    small = size // 4
    scx, scy, srad = cx / 4.0, cy / 4.0, radius / 4.0
    img = Image.new("RGBA", (small, small), (0, 0, 0, 0))
    px = img.load()
    r, g, b = color_rgb
    inv_r = 1.0 / max(1.0, srad)
    for y in range(small):
        dy = (y - scy) * inv_r
        dy2 = dy * dy
        if dy2 >= 1.0:
            continue
        for x in range(small):
            dx = (x - scx) * inv_r
            d2 = dx * dx + dy2
            if d2 < 1.0:
                d = math.sqrt(d2)
                a = int(round(peak_alpha * ((1.0 - d) ** power)))
                if a > 0:
                    px[x, y] = (r, g, b, a)
    return img.resize((size, size), Image.Resampling.BICUBIC)


def draw_rounded_capsule_rotated(size, cx, cy, length, thickness, angle_deg):
    """Return an L mask of a rotated capsule (stadium shape)."""
    # Draw unrotated on a centered canvas, then rotate smoothly
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    x0 = cx - length / 2.0
    y0 = cy - thickness / 2.0
    x1 = cx + length / 2.0
    y1 = cy + thickness / 2.0
    d.rounded_rectangle([x0, y0, x1, y1], radius=thickness / 2.0, fill=255)
    return m.rotate(angle_deg, resample=Image.Resampling.BICUBIC, center=(cx, cy))


def make_bevel_border_mask(size, cx, cy, rx, ry, thickness, n=5.0):
    outer = make_squircle_mask(size, cx, cy, rx, ry, n=n)
    inner = make_squircle_mask(size, cx, cy, rx - thickness, ry - thickness, n=n)
    return ImageChops.subtract(outer, inner)


def render_app_icon(out_png_path):
    S = 2048  # 2x supersampling -> 1024x1024
    cx, cy = S // 2, S // 2
    sq_r = 824  # 824/1024 = standard macOS HIG icon body (1648x1648 at 2048 scale)
    sq_n = 5.75  # Matches macOS Sequoia / Hex.app continuous-curvature squircle

    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    # 1. Grounded Apple-style ambient drop shadow underneath squircle
    shadow_mask = make_squircle_mask(S, cx, cy + 32, sq_r - 6, sq_r - 6, n=sq_n)
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=48))
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    shadow_fill = Image.new("RGBA", (S, S), (0, 0, 0, 118))
    shadow.paste(shadow_fill, (0, 0), shadow_mask)
    canvas = Image.alpha_composite(canvas, shadow)

    # Tight contact shadow right under bottom edge
    contact_mask = make_squircle_mask(S, cx, cy + 14, sq_r - 2, sq_r - 2, n=sq_n)
    contact_mask = contact_mask.filter(ImageFilter.GaussianBlur(radius=16))
    contact = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    contact.paste(Image.new("RGBA", (S, S), (0, 0, 0, 120)), (0, 0), contact_mask)
    canvas = Image.alpha_composite(canvas, contact)

    # 2. Obsidian squircle body
    body_mask = make_squircle_mask(S, cx, cy, sq_r, sq_r, n=sq_n)
    body = vertical_gradient(
        S,
        [
            (0.0, (31, 33, 39, 255)),
            (0.18, (21, 22, 27, 255)),
            (0.55, (13, 14, 18, 255)),
            (1.0, (7, 8, 11, 255)),
        ],
    )

    # Subtle overhead studio dome sheen (gives anodized obsidian depth)
    top_sheen = radial_glow(S, cx, cy - 700, 1180, (96, 102, 122), peak_alpha=44, power=2.2)
    body = Image.alpha_composite(body, top_sheen)

    # Subtle Blood-red internal underglow (echoes Hex eclipse.png)
    crimson_ambient = radial_glow(S, cx + 185, cy + 215, 760, (232, 96, 91), peak_alpha=52, power=2.1)
    body = Image.alpha_composite(body, crimson_ambient)

    # Secondary subtle cool rim glow top-left
    cool_ambient = radial_glow(S, cx - 280, cy - 280, 680, (170, 184, 220), peak_alpha=18, power=2.4)
    body = Image.alpha_composite(body, cool_ambient)

    # 3. Build the crisp Geometric Manga Panel Frame (bold presence at Dock size)
    pw, ph = 880, 1020
    px0, py0 = cx - pw // 2, cy - ph // 2
    px1, py1 = cx + pw // 2, cy + ph // 2
    outer_rx = 104

    # Drop shadow cast by the manga page frame onto obsidian base
    frame_shadow_mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(frame_shadow_mask).rounded_rectangle(
        [px0, py0 + 28, px1, py1 + 28], radius=outer_rx, fill=255
    )
    frame_shadow_mask = frame_shadow_mask.filter(ImageFilter.GaussianBlur(radius=38))
    frame_shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    frame_shadow.paste(Image.new("RGBA", (S, S), (0, 0, 0, 180)), (0, 0), frame_shadow_mask)
    body = Image.alpha_composite(body, frame_shadow)

    # Outer platinum/silver frame geometry + 3 crisp interior manga panel cutouts
    pad = 50
    gutter = 42
    inner_x0, inner_y0 = px0 + pad, py0 + pad
    inner_x1, inner_y1 = px1 - pad, py1 - pad
    inner_w = inner_x1 - inner_x0
    inner_h = inner_y1 - inner_y0

    # Top wide manga panel (~43% height)
    top_h = int(inner_h * 0.43)
    p1 = (inner_x0, inner_y0, inner_x1, inner_y0 + top_h)

    # Bottom row split asymmetrically (left ~41%, right ~59% — classic manga page cadence)
    bot_y0 = inner_y0 + top_h + gutter
    left_w = int((inner_w - gutter) * 0.41)
    p2 = (inner_x0, bot_y0, inner_x0 + left_w, inner_y1)
    p3 = (inner_x0 + left_w + gutter, bot_y0, inner_x1, inner_y1)

    # Exact optical center of bottom-right panel p3 (for laser-precise gem alignment!)
    gem_cx = (p3[0] + p3[2]) // 2
    gem_cy = (p3[1] + p3[3]) // 2 + 12

    # Dark recessed wells for the manga panels
    wells_mask = Image.new("L", (S, S), 0)
    wd = ImageDraw.Draw(wells_mask)
    for rect in (p1, p2, p3):
        wd.rounded_rectangle(rect, radius=38, fill=255)

    wells_fill = vertical_gradient(
        S,
        [
            (0.0, (24, 26, 33, 255)),
            (0.5, (14, 15, 20, 255)),
            (1.0, (9, 10, 14, 255)),
        ],
    )
    # Subtle stylized manga panel composition lines & screentone diagonals inside panels
    panel_art = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    padraw = ImageDraw.Draw(panel_art)
    padraw.rounded_rectangle(
        [p1[0] + 58, p1[1] + 82, p1[2] - 190, p1[1] + 110], radius=14, fill=(255, 255, 255, 36)
    )
    padraw.rounded_rectangle(
        [p1[0] + 58, p1[1] + 140, p1[2] - 340, p1[1] + 162], radius=11, fill=(255, 255, 255, 22)
    )
    for i in range(-6, 13):
        ox = p1[2] - 250 + i * 28
        padraw.line([(ox, p1[1]), (ox - 190, p1[3])], fill=(255, 255, 255, 14), width=6)

    padraw.rounded_rectangle(
        [p2[0] + 48, p2[1] + 68, p2[2] - 48, p2[3] - 68], radius=24, fill=(255, 255, 255, 18)
    )
    wells_layer = Image.composite(wells_fill, Image.new("RGBA", (S, S), (0, 0, 0, 0)), wells_mask)
    panel_art_clipped = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    panel_art_clipped.paste(panel_art, (0, 0), wells_mask)
    wells_layer = Image.alpha_composite(wells_layer, panel_art_clipped)
    body = Image.alpha_composite(body, wells_layer)

    # Outer platinum metallic frame = outer rounded rect minus the 3 panel wells
    outer_frame_mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(outer_frame_mask).rounded_rectangle(
        [px0, py0, px1, py1], radius=outer_rx, fill=255
    )
    frame_solid_mask = ImageChops.subtract(outer_frame_mask, wells_mask)

    # Brushed titanium/platinum metallic fill (echoes Hex classic.png)
    metal_grad = vertical_gradient(
        S,
        [
            (0.18, (250, 252, 255, 255)),
            (0.45, (220, 224, 234, 255)),
            (0.75, (168, 174, 188, 255)),
            (0.92, (140, 146, 160, 255)),
        ],
    )
    frame_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    frame_layer.paste(metal_grad, (0, 0), frame_solid_mask)

    # Crisp 3D machined top specular highlight on the metal frame
    shifted_down = ImageChops.offset(frame_solid_mask, 0, 6)
    top_edge_mask = ImageChops.subtract(frame_solid_mask, shifted_down)
    top_edge_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    top_edge_layer.paste(Image.new("RGBA", (S, S), (255, 255, 255, 200)), (0, 0), top_edge_mask)
    frame_layer = Image.alpha_composite(frame_layer, top_edge_layer)

    # Bottom bevel shadow on metal frame
    shifted_up = ImageChops.offset(frame_solid_mask, 0, -6)
    bot_edge_mask = ImageChops.subtract(frame_solid_mask, shifted_up)
    bot_edge_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bot_edge_layer.paste(Image.new("RGBA", (S, S), (10, 12, 18, 150)), (0, 0), bot_edge_mask)
    frame_layer = Image.alpha_composite(frame_layer, bot_edge_layer)

    body = Image.alpha_composite(body, frame_layer)

    # 4. Diagonal Frosted-Glass Censorship Slash / Protective Veil!
    # Cuts dynamically at +32 deg across the upper/mid manga page, leaving p3 cleanly framed for the gem
    slash_angle = 32.0
    slash_cx, slash_cy = cx - 10, cy - 18
    slash_len = 1180
    slash_thick = 192

    slash_mask = draw_rounded_capsule_rotated(S, slash_cx, slash_cy, slash_len, slash_thick, slash_angle)

    # Soft drop shadow underneath the floating frosted glass slash
    slash_shadow_mask = ImageChops.offset(slash_mask, 0, 24).filter(
        ImageFilter.GaussianBlur(radius=32)
    )
    slash_shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    slash_shadow.paste(Image.new("RGBA", (S, S), (0, 0, 0, 175)), (0, 0), slash_shadow_mask)
    body = Image.alpha_composite(body, slash_shadow)

    # REAL optical frost: Gaussian-blur the underlying sharp manga frame inside the slash!
    frosted_backdrop = body.filter(ImageFilter.GaussianBlur(radius=32))

    # Crisp luminous frosted-glass tint (frosted sapphire-ice over dark obsidian)
    frost_tint = vertical_gradient(
        S,
        [
            (0.22, (242, 246, 255, 86)),
            (0.50, (212, 218, 236, 56)),
            (0.78, (160, 168, 190, 38)),
        ],
    )
    frosted_glass = Image.alpha_composite(frosted_backdrop, frost_tint)

    # Warm Blood-red subsurface scatter inside frosted glass nearest the gem
    frost_crimson = radial_glow(S, gem_cx, gem_cy, 440, (232, 96, 91), peak_alpha=68, power=2.0)
    frosted_glass = Image.alpha_composite(frosted_glass, frost_crimson)

    # Composite frosted glass onto body strictly inside slash_mask
    slash_composited = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    slash_composited.paste(frosted_glass, (0, 0), slash_mask)
    body = Image.alpha_composite(body, slash_composited)

    # Crisp beveled glass edge highlight around the frosted slash
    slash_inner = draw_rounded_capsule_rotated(
        S, slash_cx, slash_cy, slash_len - 10, slash_thick - 10, slash_angle
    )
    slash_rim_mask = ImageChops.subtract(slash_mask, slash_inner)
    slash_rim_grad = vertical_gradient(
        S,
        [
            (0.18, (255, 255, 255, 225)),
            (0.55, (255, 255, 255, 115)),
            (0.85, (255, 255, 255, 52)),
        ],
    )
    slash_rim = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    slash_rim.paste(slash_rim_grad, (0, 0), slash_rim_mask)
    body = Image.alpha_composite(body, slash_rim)

    # 5. Blood-Red `#E8605B` Protective Gem / Seal (precision-centered inside panel p3!)
    # Wide ambient crimson bloom radiating onto the obsidian well
    gem_halo = radial_glow(S, gem_cx, gem_cy, 290, (232, 96, 91), peak_alpha=135, power=2.1)
    body = Image.alpha_composite(body, gem_halo)

    gem_r = 104
    # Jewel drop shadow
    gem_sh_mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(gem_sh_mask).ellipse(
        [gem_cx - gem_r, gem_cy - gem_r + 16, gem_cx + gem_r, gem_cy + gem_r + 16], fill=255
    )
    gem_sh_mask = gem_sh_mask.filter(ImageFilter.GaussianBlur(radius=22))
    gem_sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gem_sh.paste(Image.new("RGBA", (S, S), (0, 0, 0, 190)), (0, 0), gem_sh_mask)
    body = Image.alpha_composite(body, gem_sh)

    # Precision machined obsidian bezel ring cradling the Blood-red ruby jewel
    bezel_r = gem_r + 20
    bezel_mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(bezel_mask).ellipse(
        [gem_cx - bezel_r, gem_cy - bezel_r, gem_cx + bezel_r, gem_cy + bezel_r], fill=255
    )
    bezel_grad = vertical_gradient(
        S,
        [
            ((gem_cy - bezel_r) / S, (62, 66, 76, 255)),
            (gem_cy / S, (24, 25, 31, 255)),
            ((gem_cy + bezel_r) / S, (12, 13, 17, 255)),
        ],
    )
    bezel_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bezel_layer.paste(bezel_grad, (0, 0), bezel_mask)
    body = Image.alpha_composite(body, bezel_layer)

    # Deep ruby-crimson Blood jewel core (Anomaly `#E8605B` with rich internal depth, no plastic blob)
    gem_mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(gem_mask).ellipse(
        [gem_cx - gem_r, gem_cy - gem_r, gem_cx + gem_r, gem_cy + gem_r], fill=255
    )
    gem_grad = vertical_gradient(
        S,
        [
            ((gem_cy - gem_r) / S, (245, 114, 108, 255)),
            ((gem_cy + 10) / S, (220, 68, 64, 255)),
            ((gem_cy + gem_r) / S, (142, 26, 28, 255)),
        ],
    )
    # Warm internal fiery core glow at lower-center (like cut ruby refraction in Hex eclipse.png)
    gem_inner_fire = radial_glow(
        S, gem_cx, gem_cy + 28, gem_r * 0.92, (255, 130, 105), peak_alpha=125, power=2.0
    )
    gem_img = Image.alpha_composite(gem_grad, gem_inner_fire)

    # Sleek razor-thin top-arc glass reflection crescent (modern iOS/macOS jewel specular)
    arc_outer = Image.new("L", (S, S), 0)
    ImageDraw.Draw(arc_outer).ellipse(
        [gem_cx - gem_r + 14, gem_cy - gem_r + 12, gem_cx + gem_r - 14, gem_cy - 6], fill=255
    )
    arc_inner = Image.new("L", (S, S), 0)
    ImageDraw.Draw(arc_inner).ellipse(
        [gem_cx - gem_r + 10, gem_cy - gem_r + 36, gem_cx + gem_r - 10, gem_cy + 34], fill=255
    )
    crescent = ImageChops.subtract(arc_outer, arc_inner).filter(ImageFilter.GaussianBlur(radius=6))
    spec_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    spec_layer.paste(Image.new("RGBA", (S, S), (255, 240, 238, 155)), (0, 0), crescent)
    gem_img = Image.alpha_composite(gem_img, spec_layer)

    gem_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gem_layer.paste(gem_img, (0, 0), gem_mask)
    body = Image.alpha_composite(body, gem_layer)

    # Crisp subtle crimson-pink rim on jewel
    gem_inner_m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(gem_inner_m).ellipse(
        [gem_cx - gem_r + 5, gem_cy - gem_r + 5, gem_cx + gem_r - 5, gem_cy + gem_r - 5], fill=255
    )
    gem_rim_m = ImageChops.subtract(gem_mask, gem_inner_m)
    gem_rim = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gem_rim.paste(Image.new("RGBA", (S, S), (255, 196, 190, 145)), (0, 0), gem_rim_m)
    body = Image.alpha_composite(body, gem_rim)

    # 6. Outer Obsidian Squircle Hairline Rim Specular Highlight (finishing touch!)
    rim_mask = make_bevel_border_mask(S, cx, cy, sq_r, sq_r, thickness=6, n=sq_n)
    rim_grad = vertical_gradient(
        S,
        [
            (0.08, (255, 255, 255, 96)),
            (0.28, (255, 255, 255, 36)),
            (0.70, (255, 255, 255, 14)),
            (0.92, (255, 255, 255, 40)),
        ],
    )
    rim_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    rim_layer.paste(rim_grad, (0, 0), rim_mask)
    body = Image.alpha_composite(body, rim_layer)

    # Clip entire obsidian body strictly inside squircle mask and place over drop shadow
    clipped_body = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    clipped_body.paste(body, (0, 0), body_mask)
    final_hi = Image.alpha_composite(canvas, clipped_body)

    # Downsample 2048 -> 1024 with Lanczos for razor-sharp anti-aliasing
    final_1024 = final_hi.resize((1024, 1024), Image.Resampling.LANCZOS)
    final_1024.save(out_png_path, "PNG")
    print(f"Saved master 1024x1024 icon -> {out_png_path}")
    return final_1024


def render_menubar_icons(out_dir):
    """Render crisp 36x36 (@2x 18pt) macOS menu bar template icons (idle & active)."""
    for name, active in [("menubar-idle@2x.png", False), ("menubar-active@2x.png", True)]:
        S = 144  # 4x supersampled -> 36x36
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        fg = (0, 0, 0, 255)
        # Outer rounded manga frame
        d.rounded_rectangle([24, 16, 120, 128], radius=18, outline=fg, width=11)
        # Inner horizontal divider
        d.line([(24, 62), (120, 62)], fill=fg, width=9)
        # Inner vertical divider (bottom half)
        d.line([(66, 62), (66, 128)], fill=fg, width=9)
        if active:
            # Diagonal veil slash + crisp cutout badge dot at bottom-right
            d.line([(16, 98), (128, 34)], fill=fg, width=12)
            # Clear small halo around active dot so silhouette stays razor-crisp at 18pt
            d.ellipse([80, 82, 130, 132], fill=(0, 0, 0, 0))
            d.ellipse([88, 90, 122, 124], fill=fg)
        out_path = os.path.join(out_dir, name)
        img.resize((36, 36), Image.Resampling.LANCZOS).save(out_path, "PNG")
        print(f"Saved menu bar icon -> {out_path}")


def build_icns(master_img, out_dir):
    iconset_dir = os.path.join(out_dir, "AppIcon.iconset")
    os.makedirs(iconset_dir, exist_ok=True)
    specs = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]
    for fname, px in specs:
        resized = master_img.resize((px, px), Image.Resampling.LANCZOS)
        resized.save(os.path.join(iconset_dir, fname), "PNG")

    icns_path = os.path.join(out_dir, "AppIcon.icns")
    subprocess.run(["iconutil", "-c", "icns", iconset_dir, "-o", icns_path], check=True)
    print(f"Built macOS icns -> {icns_path} ({os.path.getsize(icns_path)} bytes)")
    return icns_path


if __name__ == "__main__":
    master_png = os.path.join(OUT_DIR, "icon_1024.png")
    master = render_app_icon(master_png)
    build_icns(master, OUT_DIR)
    render_menubar_icons(OUT_DIR)
