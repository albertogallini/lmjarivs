"""
Standalone orb window for jarvis-code's voice assistant mode.

Runs as its OWN process (launched via subprocess.Popen from
cli.voice_assistant) rather than a thread in the main process -- pygame/SDL
wants to own the main thread of whatever process it's running in,
especially on macOS, and the main voice-assistant loop already needs its
own main thread for mic recording/STT/TTS orchestration. Communicating via
a tiny JSON state file (polled a few times a second) is far simpler and
more robust than trying to share one process's event loop between two
different GUI/audio subsystems.

State file schema (written atomically by the controlling process):
    {"mode": "idle" | "listening" | "thinking" | "speaking",
     "amplitude": 0.0-1.0,
     "quit": false}

Visual design matches a reference "JARVIS HUD" image exactly (minus the
text): a near-black background with several concentric GLOWING NEON LINE
rings, each a distinct style -- two outer thin segmented/gapped rings, a
ring of small rectangular "digital block" dashes, a radial tick-mark
gauge ring, a thin crisp solid ring, a zigzag/scalloped ring, and an inner
solid ring around a DARK center. This is deliberately NOT a lit/shaded 3D
solid (an earlier attempt rendered glossy Phong-lit tori, which the user
correctly rejected as "totally different") -- it's flat, mostly face-on
emissive line geometry (additive-blended for the glow/bloom look),
rendered via a real perspective camera with a slow, subtle orbit so it is
genuinely 3D (depth, parallax) without abandoning the reference's flat
"HUD icon" aesthetic. Each ring spins independently (alternating
direction) around the shared view axis, and amplitude drives a bump.
"""
import json
import math
import sys
from pathlib import Path

import pygame
from OpenGL.GL import *
from OpenGL.GLU import gluPerspective


SIZE = 190          # the circular HUD's own area (width == height)
BEZEL = 16          # px -- metal frame width around the HUD
PLATE_HEIGHT = 46   # px -- separate control plate ABOVE the circle, holding the toggle switch
WIN_W, WIN_H = SIZE, SIZE + PLATE_HEIGHT  # actual window size: circle + plate stacked vertically
MARGIN = 24  # px from the screen edge when pinned bottom-right

C_BRIGHT = (0.75, 0.97, 1.0)
C_MID = (0.35, 0.85, 1.0)
C_DIM = (0.15, 0.55, 0.8)

MODE_INTENSITY = {"idle": 0.55, "listening": 0.85, "thinking": 0.7, "speaking": 1.0}

# (radius, style, color, spin_speed, spin_dir, extra...)
# style in {"solid", "segmented", "ticks", "blocks"}
_RINGS = [
    (2.35, "segmented", C_MID,   6,  1,  {"segments": 10, "gap": 0.12, "width": 0.018, "seed": 11}),
    (2.10, "segmented", C_MID,   8, -1,  {"segments": 9,  "gap": 0.18, "width": 0.018, "seed": 23}),
    (1.82, "blocks",    C_BRIGHT, 10, 1,  {"count": 70, "gap_every": 9, "width": 0.028, "seed": 37}),
    (1.58, "ticks",     C_DIM,   -12, -1, {"count": 60, "length": 0.10, "width": 0.015, "seed": 53}),
    (1.35, "solid",     C_BRIGHT, 0,  1,  {"width": 0.018}),
    (1.12, "ticks",     C_MID,    14, -1, {"count": 34, "length": 0.055, "width": 0.022, "seed": 71}),
    (0.86, "solid",     C_BRIGHT, 0,  1,  {"width": 0.018}),
]


def _wobble(seed: int, i: int, spread: float = 1.0) -> float:
    """Deterministic pseudo-random value in [-spread, spread], stable per
    (seed, i) across frames -- the reference image's ring textures are
    NOT perfectly mechanically regular (gaps/segment lengths vary), but a
    true-random value recomputed every frame would just look like flicker
    rather than a fixed, slightly-irregular pattern that simply rotates."""
    h = (seed * 92821 + i * 2654435761) & 0xFFFFFFFF
    return (((h % 2000) / 1000.0) - 1.0) * spread


def _read_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {"mode": "idle", "amplitude": 0.0, "quit": False}


def _position_bottom_right() -> None:
    import os
    try:
        info = pygame.display.Info()
        screen_w, screen_h = info.current_w, info.current_h
    except Exception:
        screen_w, screen_h = 1440, 900
    x = max(0, screen_w - WIN_W - MARGIN)
    y = max(0, screen_h - WIN_H - MARGIN)
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"{x},{y}"


def _force_focus(title: str) -> None:
    """Bring this window to the front and make it the key (focused)
    window immediately on launch. Regression this directly fixes:
    diagnosed live -- a borderless (pygame.NOFRAME) window spawned from a
    background subprocess doesn't automatically receive OS focus, and on
    macOS the FIRST click on an unfocused window is normally consumed
    just to focus it (NSView.acceptsFirstMouse defaults to NO) rather
    than being delivered as a real click -- so the toggle looked
    "inactive" because the very first click never actually reached
    pygame's event queue as a MOUSEBUTTONDOWN at all. Forcing focus
    immediately means there's no unfocused state left for a click to
    "spend" on just activating the window."""
    try:
        from AppKit import NSApp, NSApplication, NSApplicationActivationPolicyAccessory
        import time
        NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)
        for _ in range(20):
            for win in NSApp.windows():
                if str(win.title()) == title:
                    win.makeKeyAndOrderFront_(None)
                    NSApp.activateIgnoringOtherApps_(True)
                    return
            time.sleep(0.05)
    except Exception:
        pass  # best-effort -- a missed focus-grab just means the old double-click-needed behavior


_ICON_PATH = Path(__file__).parent / "icons" / "jarvis_icon.png"


def _set_window_icon(icon_path: Path = _ICON_PATH) -> None:
    """Set the SDL/pygame window icon before display.set_mode()."""
    try:
        if not icon_path.is_file():
            return
        pygame.display.set_icon(pygame.image.load(str(icon_path)))
    except Exception:
        pass


def _set_app_icon(icon_path: Path = _ICON_PATH) -> None:
    """
    Replace this process's own Dock/app-switcher icon with the Jarvis HUD
    glyph (same concentric-ring motif as the orb itself, pre-rendered to a
    static PNG since a Dock icon has no need to be live-animated) instead
    of macOS's generic default for an unbundled Python/SDL process.
    Best-effort and silent on failure -- a missing icon file or PyObjC
    import error just means the default icon stays, same posture as
    _force_focus's own failure handling."""
    try:
        from AppKit import NSApp, NSImage
        if not icon_path.is_file():
            return
        image = NSImage.alloc().initWithContentsOfFile_(str(icon_path))
        if image is not None:
            NSApp.setApplicationIconImage_(image)
    except Exception:
        pass  # best-effort -- a missing/failed icon swap just leaves the default one


def _find_window(title: str):
    """Return the AppKit NSWindow matching `title`, or None."""
    try:
        from AppKit import NSApp
        for win in NSApp.windows():
            if str(win.title()) == title:
                return win
    except Exception:
        pass
    return None


def _mouse_screen_state() -> tuple[tuple[float, float], bool] | None:
    """Return ((x, y), left_button_down) in global Cocoa screen coords."""
    try:
        from AppKit import NSEvent
        loc = NSEvent.mouseLocation()
        left_down = bool(NSEvent.pressedMouseButtons() & 1)
        return (float(loc.x), float(loc.y)), left_down
    except Exception:
        return None


def _quad_segment(p1, p2, half_width: float, color, alpha: float) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy) or 1.0
    px, py = -dy / length * half_width, dx / length * half_width
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_QUADS)
    glVertex3f(p1[0] + px, p1[1] + py, p1[2])
    glVertex3f(p2[0] + px, p2[1] + py, p2[2])
    glVertex3f(p2[0] - px, p2[1] - py, p2[2])
    glVertex3f(p1[0] - px, p1[1] - py, p1[2])
    glEnd()


def _glow_lines(points, color, intensity: float, base_half_width: float, closed: bool = True) -> None:
    """Draw a polyline as REAL quad geometry (not GL_LINES) at several
    progressively wider/fainter half-widths with additive blending --
    macOS's OpenGL driver silently ignores glLineWidth above 1.0 in many
    configurations, so faking a glow by varying line width never actually
    rendered anything wider; building actual triangle/quad geometry for
    the width is portable and guaranteed to show up. Bumped to 5 passes
    with much higher outer alpha -- the first attempt's halo was too
    faint to read as a glow at all."""
    n = len(points)
    segs = n if closed else n - 1
    passes = (
        (base_half_width * 6.0, 0.10),
        (base_half_width * 4.0, 0.18),
        (base_half_width * 2.5, 0.30),
        (base_half_width * 1.5, 0.55),
        (base_half_width, 1.0),
    )
    for half_width, alpha_mul in passes:
        for i in range(segs):
            _quad_segment(points[i], points[(i + 1) % n], half_width, color, intensity * alpha_mul)


def _circle_points(radius: float, segments: int = 96, z: float = 0.0):
    return [(radius * math.cos(2 * math.pi * i / segments),
             radius * math.sin(2 * math.pi * i / segments), z) for i in range(segments)]


def _ring_solid(radius: float, color, intensity: float, width: float) -> None:
    _glow_lines(_circle_points(radius), color, intensity, width, closed=True)


def _ring_segmented(radius: float, phase: float, segments: int, gap: float, color, intensity: float,
                     width: float, seed: int) -> None:
    """Several long arcs with real, UNEVEN gaps -- the two outer "broken
    ring" layers in the reference image aren't uniformly spaced/sized."""
    base_span = (2 * math.pi / segments) * (1 - gap)
    for s in range(segments):
        span = base_span * (1.0 + 0.35 * _wobble(seed, s))
        start = phase + 2 * math.pi * s / segments + 0.4 * _wobble(seed + 1, s)
        pts = [(radius * math.cos(start + span * k / 20), radius * math.sin(start + span * k / 20), 0.0)
               for k in range(21)]
        _glow_lines(pts, color, intensity, width, closed=False)


def _ring_blocks(radius: float, phase: float, count: int, gap_every: int, color, intensity: float,
                  width: float, seed: int) -> None:
    """A near-continuous ring of short rectangular dashes with occasional
    gaps and varied lengths -- the "digital/barcode" textured ring."""
    for i in range(count):
        if (i + int(3 * _wobble(seed, i, 1))) % gap_every == 0:
            continue
        a0 = phase + 2 * math.pi * i / count
        frac = 0.45 + 0.35 * (0.5 + 0.5 * _wobble(seed + 1, i))
        a1 = a0 + (2 * math.pi / count) * frac
        pts = [(radius * math.cos(a0), radius * math.sin(a0), 0.0),
               (radius * math.cos(a1), radius * math.sin(a1), 0.0)]
        _glow_lines(pts, color, intensity, width, closed=False)


def _ring_ticks(radius: float, phase: float, count: int, length: float, color, intensity: float,
                 width: float, seed: int = 0) -> None:
    """A gauge-like ring of radial ticks -- lengths/presence vary a bit so
    it reads as a dial, not a perfectly mechanical stencil."""
    for i in range(count):
        if seed and _wobble(seed + 2, i) > 0.7:
            continue  # occasional missing tick, like the reference's gaps
        a = phase + 2 * math.pi * i / count
        ca, sa = math.cos(a), math.sin(a)
        this_len = length * (1.0 + (0.3 * _wobble(seed, i) if seed else 0.0))
        pts = [(radius * ca, radius * sa, 0.0), ((radius - this_len) * ca, (radius - this_len) * sa, 0.0)]
        _glow_lines(pts, color, intensity, width, closed=False)


def _draw_ring(entry, phase: float, intensity: float, bump: float) -> None:
    radius, style, color, _, _, extra = entry
    radius = radius * (1.0 + bump * 0.06)
    width = extra.get("width", 0.018)
    seed = extra.get("seed", 0)
    if style == "solid":
        _ring_solid(radius, color, intensity, width)
    elif style == "segmented":
        _ring_segmented(radius, phase, extra["segments"], extra["gap"], color, intensity, width, seed)
    elif style == "blocks":
        _ring_blocks(radius, phase, extra["count"], extra["gap_every"], color, intensity, width, seed)
    elif style == "ticks":
        _ring_ticks(radius, phase, extra["count"], extra["length"], color, intensity, width, seed)


def _circle_fan_2d(cx: float, cy: float, r: float, color, alpha: float, segments: int = 32) -> None:
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(cx, cy)
    for i in range(segments + 1):
        a = 2 * math.pi * i / segments
        glVertex2f(cx + r * math.cos(a), cy + r * math.sin(a))
    glEnd()


def _lens_flare_overlay(size: int, intensity: float, pulse: float) -> None:
    """An unmistakable soft bright "reflection" blob at a FIXED point on
    the window (upper-right, like a light source), drawn in 2D screen
    space on top of the 3D scene -- the previous attempt (a thin glint
    traced along a ring's own geometry) was too subtle to read against
    the already-bright ring texture; a plain, sizeable lens-flare blob
    where the background is mostly dark is unambiguous regardless of
    what else is on screen."""
    cx, cy = size * 0.76, size * 0.22
    layers = ((size * 0.20, 0.10), (size * 0.12, 0.18), (size * 0.06, 0.35), (size * 0.025, 0.8))
    for r, a in layers:
        _circle_fan_2d(cx, cy, r, (1.0, 1.0, 1.0), a * intensity * pulse)
    # A couple of smaller secondary flare dots along the line to the
    # center, like a real lens flare's streak of ghosts.
    for frac, scale in ((0.45, 0.4), (0.15, 0.25)):
        fx = cx + (size * 0.5 - cx) * (1 - frac)
        fy = cy + (size * 0.5 - cy) * (1 - frac)
        _circle_fan_2d(fx, fy, size * 0.02 * scale, (0.8, 0.95, 1.0), 0.25 * intensity * pulse)


_BEZEL_LIGHT_ANGLE = math.radians(-135)  # upper-left, matching the lens flare's general side


def _annulus_wedge(cx: float, cy: float, r0: float, r1: float, a0: float, a1: float, color) -> None:
    glColor4f(color[0], color[1], color[2], 1.0)  # explicit opaque alpha -- see main()'s transparent window
    glBegin(GL_QUADS)
    glVertex2f(cx + r0 * math.cos(a0), cy + r0 * math.sin(a0))
    glVertex2f(cx + r1 * math.cos(a0), cy + r1 * math.sin(a0))
    glVertex2f(cx + r1 * math.cos(a1), cy + r1 * math.sin(a1))
    glVertex2f(cx + r0 * math.cos(a1), cy + r0 * math.sin(a1))
    glEnd()


def _draw_metal_frame(size: int, bezel: int) -> None:
    """A circular brushed-metal bezel (an annulus, not a rectangular
    picture-frame) around the circular HUD -- a flat rectangular frame
    around a round display read as a cartoon cutout rather than a real
    instrument housing. Shaded with a real directional gradient (like a
    curved metal surface catching light unevenly from one side) plus
    subtle brushed-texture streaks, which is what actually sells "metal"
    over a flat painted color."""
    cx = cy = size / 2.0
    outer_r = size / 2.0
    inner_r = outer_r - bezel

    # Corners outside the circle (the window is square, the bezel is
    # round) -- fill ONLY the area beyond outer_r, using the same
    # angular-wedge technique as the bezel itself (NOT a single
    # full-window quad, which would blot out the glowing HUD rendered
    # underneath in the inner circle -- diagnosed live earlier: that was
    # exactly the bug that made all the rings disappear). True window
    # transparency was explored and found blocked by SDL2 (no transparent-
    # window support until SDL3), so per the user's request this is now a
    # brushed-metal PANEL (same directional-lighting + brushed-streak
    # shading as the bezel ring, just darker/flatter/recessed) instead of
    # a flat painted color -- reads as "the HUD is set into a metal
    # housing" rather than a dial floating over a plain backdrop.
    corner_segments = 64
    big_r = size * 0.75  # comfortably past every square corner's distance from center
    for i in range(corner_segments):
        a0 = 2 * math.pi * i / corner_segments
        a1 = 2 * math.pi * (i + 1) / corner_segments
        mid_a = (a0 + a1) / 2
        lit = (math.cos(mid_a - _BEZEL_LIGHT_ANGLE) + 1) / 2
        streak = 1.0 + 0.05 * (((i * 2654435761) % 1000) / 1000.0 - 0.5)
        shade = (0.05 + 0.09 * lit) * streak  # darker/flatter than the raised bezel rim
        color = (shade * 0.95, shade * 0.98, shade * 1.03)
        _annulus_wedge(cx, cy, outer_r, big_r, a0, a1, color)
        # A faint seam right at the bezel/panel boundary -- like the edge
        # of a recessed plate catching a sliver of light.
        seam = (0.03 + 0.1 * lit) * streak
        _annulus_wedge(cx, cy, outer_r, outer_r + 2, a0, a1, (seam, seam * 1.03, seam * 1.08))

    segments = 90
    radial_steps = 6  # sub-bands across the bezel width -- gives it a curved cross-section
    for i in range(segments):
        a0 = 2 * math.pi * i / segments
        a1 = 2 * math.pi * (i + 1) / segments
        mid_a = (a0 + a1) / 2
        # Directional lighting term: brighter facing _BEZEL_LIGHT_ANGLE,
        # darker on the opposite side -- this alone is most of what makes
        # a flat-shaded ring read as a curved metal surface.
        lit = (math.cos(mid_a - _BEZEL_LIGHT_ANGLE) + 1) / 2
        streak = 1.0 + 0.06 * (((i * 2654435761) % 1000) / 1000.0 - 0.5)  # brushed-metal micro-variation
        base = 0.14 + 0.34 * lit
        for s in range(radial_steps):
            # Cross-section shading: darker at the two edges (outer rim
            # and inner rim, like a rounded bevel), brighter in the
            # middle of the band -- a simple triangular profile.
            frac = s / (radial_steps - 1)
            curve = 1.0 - abs(frac - 0.5) * 1.5
            shade = max(0.08, base * (0.55 + 0.6 * curve)) * streak
            color = (shade * 0.92, shade * 0.95, shade * 1.02)  # faint cool metal tint
            r0 = outer_r - bezel * frac
            r1 = outer_r - bezel * (frac + 1.0 / radial_steps)
            _annulus_wedge(cx, cy, r1, r0, a0, a1, color)

    # A crisp bright rim highlight on the lit side only -- the specular
    # edge-highlight real curved metal shows right at its silhouette.
    hi_span = math.radians(70)
    hi_segments = 24
    for i in range(hi_segments):
        a0 = _BEZEL_LIGHT_ANGLE - hi_span / 2 + hi_span * i / hi_segments
        a1 = _BEZEL_LIGHT_ANGLE - hi_span / 2 + hi_span * (i + 1) / hi_segments
        mid_a = (a0 + a1) / 2
        strength = max(0.0, math.cos(mid_a - _BEZEL_LIGHT_ANGLE))
        c = 0.35 + 0.5 * strength
        _annulus_wedge(cx, cy, outer_r - 2, outer_r, a0, a1, (c, c, c * 1.03))

    def bolt(bx: float, by: float, r: float) -> None:
        glColor4f(0.05, 0.05, 0.06, 1.0)
        glBegin(GL_TRIANGLE_FAN)
        glVertex2f(bx, by)
        for i in range(17):
            a = 2 * math.pi * i / 16
            glVertex2f(bx + r * math.cos(a), by + r * math.sin(a))
        glEnd()
        glColor4f(0.42, 0.43, 0.47, 1.0)
        glBegin(GL_TRIANGLE_FAN)
        glVertex2f(bx, by)
        for i in range(13):
            a = 2 * math.pi * i / 12
            glVertex2f(bx + r * 0.72 * math.cos(a), by + r * 0.72 * math.sin(a))
        glEnd()
        hl = r * 0.28
        glColor4f(0.75, 0.78, 0.82, 1.0)
        glBegin(GL_TRIANGLE_FAN)
        glVertex2f(bx - r * 0.22, by - r * 0.22)
        for i in range(9):
            a = 2 * math.pi * i / 8
            glVertex2f(bx - r * 0.22 + hl * math.cos(a), by - r * 0.22 + hl * math.sin(a))
        glEnd()

    bolt_r_pos = (outer_r + inner_r) / 2
    for angle_deg in (45, 135, 225, 315):
        a = math.radians(angle_deg)
        bolt(cx + bolt_r_pos * math.cos(a), cy + bolt_r_pos * math.sin(a), bezel * 0.3)


def _toggle_dims() -> tuple[float, float]:
    """Single source of truth for the toggle's size -- shared by hit-
    testing and drawing so they can never drift apart. Sized to comfortably
    fit within PLATE_HEIGHT now that it lives on its own control plate
    above the circle, rather than being squeezed into the thin bezel band
    (which is what made it hard to spot/hit before)."""
    return PLATE_HEIGHT * 0.78, PLATE_HEIGHT * 0.3


def _toggle_center() -> tuple[float, float]:
    """Center of the toggle within the plate's own LOCAL coordinate space
    (0,0)=plate's top-left, (WIN_W, PLATE_HEIGHT)=plate's bottom-right --
    this is also directly window/mouse-event space, since the plate
    occupies exactly the top PLATE_HEIGHT rows of the window (see main()'s
    glViewport call for the plate pass)."""
    return WIN_W / 2.0, PLATE_HEIGHT / 2.0


def _toggle_hit_test(pos: tuple[int, int]) -> bool:
    """True if a mouse click at `pos` (window pixel coords) landed on the
    toggle switch -- valid whenever pos falls in the plate's own row
    range, which it does automatically since the plate IS the top
    PLATE_HEIGHT rows of the window."""
    tx, ty = _toggle_center()
    half_w, half_h = _toggle_dims()
    return (tx - half_w <= pos[0] <= tx + half_w) and (ty - half_h <= pos[1] <= ty + half_h)


def _rounded_rect(cx: float, cy: float, half_w: float, half_h: float, color, alpha: float = 1.0) -> None:
    """A rounded rectangle approximated with a center quad + 4 edge caps +
    4 corner arcs -- good enough at this size, avoids pulling in a real
    rounded-rect primitive for a single small UI element."""
    r = half_h
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_QUADS)
    glVertex2f(cx - half_w + r, cy - half_h)
    glVertex2f(cx + half_w - r, cy - half_h)
    glVertex2f(cx + half_w - r, cy + half_h)
    glVertex2f(cx - half_w + r, cy + half_h)
    glEnd()
    for sx in (-1, 1):
        ccx = cx + sx * (half_w - r)
        glBegin(GL_TRIANGLE_FAN)
        glVertex2f(ccx, cy)
        steps = 16
        a0 = -math.pi / 2 if sx > 0 else math.pi / 2
        for i in range(steps + 1):
            a = a0 + math.pi * i / steps
            glVertex2f(ccx + r * math.cos(a), cy + r * math.sin(a))
        glEnd()


def _draw_control_plate(width: int, height: int, t: float) -> None:
    """A separate brushed-metal plate spanning the top of the window,
    above the circular HUD -- per the user's explicit request, the
    toggle switch lives on its OWN plate rather than embedded in the
    circle's bezel. Same directional-lighting + brushed-streak shading
    recipe as the circular bezel/corner panel (see _draw_metal_frame),
    just applied to a flat rectangle instead of an annulus."""
    glDisable(GL_BLEND)
    light_x = width * 0.22  # roughly matching the circular bezel's own light direction
    bands = 40
    for i in range(bands):
        x0 = width * i / bands
        x1 = width * (i + 1) / bands
        xm = (x0 + x1) / 2
        lit = max(0.0, 1.0 - abs(xm - light_x) / (width * 0.75))
        streak = 1.0 + 0.05 * (((i * 2654435761) % 1000) / 1000.0 - 0.5)
        for s, frac_range in enumerate(((0, 0.5), (0.5, 1.0))):
            frac = (frac_range[0] + frac_range[1]) / 2
            curve = 1.0 - abs(frac - 0.5) * 1.3
            shade = (0.08 + 0.22 * lit) * (0.6 + 0.6 * curve) * streak
            color = (shade * 0.95, shade * 0.98, shade * 1.03)
            glColor3f(*color)
            glBegin(GL_QUADS)
            glVertex2f(x0, height * frac_range[0])
            glVertex2f(x1, height * frac_range[0])
            glVertex2f(x1, height * frac_range[1])
            glVertex2f(x0, height * frac_range[1])
            glEnd()
    # Bottom edge seam where the plate meets the circle's bezel.
    glColor3f(0.03, 0.035, 0.045)
    glBegin(GL_QUADS)
    glVertex2f(0, height - 2)
    glVertex2f(width, height - 2)
    glVertex2f(width, height)
    glVertex2f(0, height)
    glEnd()
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)


def _draw_toggle_switch(listening: bool, intensity: float, t: float) -> None:
    """A metal rocker/slide toggle switch on its own control plate above
    the circle -- per the user's explicit request, a physical-looking
    control (not a software checkbox) that starts/stops Jarvis listening.
    OFF is dark brushed metal with the knob on the left; ON slides the
    knob right and lights it up (cyan, pulsing gently) so the state reads
    at a glance even from a distance.

    Self-contained blend-state management: the track/knob are opaque
    (need blending OFF to actually read as solid metal -- additive
    blending can only brighten, so an "opaque" dark color drawn with it
    enabled would barely show up against the plate at all), while the
    "listening" glow halo needs additive blending for a real glow. Each
    part sets what it needs rather than relying on the caller's state."""
    tx, ty = _toggle_center()
    half_w, half_h = _toggle_dims()

    glDisable(GL_BLEND)
    # Bright outline first (drawn slightly larger, shows as a border) --
    # without this the dark track barely registered against the already-
    # dark bezel/panel at a glance (diagnosed live from a screenshot).
    outline = (0.5, 0.75, 0.85) if listening else (0.35, 0.38, 0.42)
    _rounded_rect(tx, ty, half_w + 2, half_h + 2, outline, 1.0)
    # Track (recessed, dark metal).
    _rounded_rect(tx, ty, half_w, half_h, (0.08, 0.09, 0.11), 1.0)
    _rounded_rect(tx, ty, half_w - 2, half_h - 2, (0.18, 0.2, 0.23), 1.0)

    knob_r = half_h - 3
    knob_x = tx + (half_w - half_h) * (0.75 if listening else -0.75)
    pulse = 0.7 + 0.3 * (math.sin(t * 6.0) + 1) / 2
    knob_color = (0.55 + 0.35 * pulse, 0.92, 1.0) if listening else (0.55, 0.57, 0.62)

    glColor4f(knob_color[0], knob_color[1], knob_color[2], 1.0)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(knob_x, ty)
    for i in range(17):
        a = 2 * math.pi * i / 16
        glVertex2f(knob_x + knob_r * math.cos(a), ty + knob_r * math.sin(a))
    glEnd()
    glColor4f(0.85, 0.95, 1.0, 1.0 if listening else 0.5)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(knob_x - knob_r * 0.25, ty - knob_r * 0.25)
    for i in range(9):
        a = 2 * math.pi * i / 8
        glVertex2f(knob_x - knob_r * 0.25 + knob_r * 0.3 * math.cos(a),
                   ty - knob_r * 0.25 + knob_r * 0.3 * math.sin(a))
    glEnd()

    # Unconditionally restore additive blending before returning -- the
    # NEXT frame's 3D ring pass assumes it's already enabled (it's only
    # set up once before the main loop starts, not re-armed every frame),
    # so leaving it disabled here (the "not listening" path never turns
    # it back on otherwise) would silently break the glow on every
    # subsequent frame, not just this one.
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    if listening:
        glColor4f(0.3, 0.9, 1.0, 0.35 * intensity * pulse)
        glBegin(GL_TRIANGLE_FAN)
        glVertex2f(knob_x, ty)
        for i in range(25):
            a = 2 * math.pi * i / 24
            glVertex2f(knob_x + knob_r * 2.2 * math.cos(a), ty + knob_r * 2.2 * math.sin(a))
        glEnd()


def _center_glow(intensity: float) -> None:
    """A faint soft glow patch hugging the inner ring's edge, like the
    reference's subtle inner haze."""
    for r, a in ((0.82, 0.05), (0.78, 0.04)):
        _glow_lines(_circle_points(r, 48), C_DIM, intensity * a, 0.01, closed=True)


def _filled_circle_3d(cx: float, cy: float, r: float, color, alpha: float, segments: int = 40) -> None:
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_TRIANGLE_FAN)
    glVertex3f(cx, cy, 0.0)
    for i in range(segments + 1):
        a = 2 * math.pi * i / segments
        glVertex3f(cx + r * math.cos(a), cy + r * math.sin(a), 0.0)
    glEnd()


C_THINKING = (1.0, 0.8, 0.15)  # warm amber/yellow -- deliberately distinct from the cyan used everywhere else


def _center_light(mode: str, intensity: float, bump: float, t: float) -> None:
    """A soft light glowing in the center -- blue/cyan normally, brightness
    driven by real speaking amplitude (via `bump`) so it visibly pulses
    while Jarvis is actually talking. Per the user's explicit request,
    "thinking" gets its own distinct look: a slow-flashing YELLOW instead
    of the usual blue, so the mode is readable from the center light
    alone, not just the surrounding rings' color. Styled like glass
    rather than a flat glowing blob: a crisp thin rim (light catching the
    edge of a dome), and a small bright off-center specular dot (the
    classic "glass sphere" highlight) at a fixed position consistent with
    the bezel's own light direction."""
    r_outer = 0.5
    if mode == "thinking":
        color = C_THINKING
        flash = (math.sin(t * 2.2) + 1) / 2  # slow -- a calm "working on it", not an alarm
        brightness = 0.12 + 0.55 * flash
    else:
        color = C_BRIGHT
        brightness = (0.10 + 0.12 * intensity) + bump * 0.85

    # Note: this pass uses additive blending throughout (see main()), which
    # can only brighten, never darken -- so the "glass" look comes from a
    # brighter core + crisp rim + specular dot layered together, rather
    # than an (impossible, under additive blending) darkened Fresnel band.
    for r, a in ((0.55, 0.08), (0.42, 0.13), (0.30, 0.22), (0.16, 0.4)):
        _filled_circle_3d(0.0, 0.0, r, color, a * brightness)

    # Crisp thin glass rim.
    _glow_lines(_circle_points(r_outer, 56), color, 0.5 + 0.5 * brightness, 0.006, closed=True)

    # Off-center specular glint, like light catching a curved glass
    # surface -- fixed angle/position, not rotating with anything.
    hl_angle = _BEZEL_LIGHT_ANGLE
    hl_x = r_outer * 0.45 * math.cos(hl_angle)
    hl_y = r_outer * 0.45 * math.sin(hl_angle)
    for r, a in ((0.09, 0.3), (0.045, 0.6), (0.02, 1.0)):
        _filled_circle_3d(hl_x, hl_y, r, (0.9, 0.98, 1.0), a * (0.4 + 0.6 * brightness))


def _write_control(control_path: Path, listening: bool) -> None:
    control_path.write_text(json.dumps({"listening": listening}))


def main(state_path: str) -> None:
    path = Path(state_path)
    # The controlling process (cli.jarvis_code) READS this one -- the
    # reverse direction of `path` above, written by a click on the
    # toggle switch below. Two one-way files are simpler and more robust
    # than trying to make one file bidirectional between two processes
    # that poll it independently.
    control_path = Path(str(state_path) + ".control")
    listening = False
    _write_control(control_path, listening)

    pygame.init()
    _position_bottom_right()
    pygame.display.set_caption("Jarvis")
    _set_window_icon()
    pygame.display.set_mode((WIN_W, WIN_H), pygame.DOUBLEBUF | pygame.OPENGL | pygame.NOFRAME)
    _force_focus("Jarvis")
    _set_app_icon()
    clock = pygame.time.Clock()

    glMatrixMode(GL_PROJECTION)
    gluPerspective(32, 1.0, 0.1, 50.0)  # aspect=1.0 -- always paired with a SIZE x SIZE viewport below
    glMatrixMode(GL_MODELVIEW)
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)  # additive -- neon glow, not realistic shading
    glEnable(GL_LINE_SMOOTH)
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)

    phases = [0.0] * len(_RINGS)
    bump = 0.0
    t = 0.0
    prev_mode = "idle"
    dragging = False
    drag_win = None
    drag_start_mouse: tuple[float, float] | None = None
    drag_start_origin: tuple[float, float] | None = None
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if _toggle_hit_test(e.pos):
                    listening = not listening
                    _write_control(control_path, listening)
                else:
                    win = _find_window("Jarvis")
                    mstate = _mouse_screen_state()
                    if win is not None and mstate is not None:
                        origin = win.frame().origin
                        dragging = True
                        drag_win = win
                        drag_start_mouse = mstate[0]
                        drag_start_origin = (float(origin.x), float(origin.y))
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                dragging = False
                drag_win = None

        if dragging and drag_win is not None and drag_start_mouse is not None and drag_start_origin is not None:
            mstate = _mouse_screen_state()
            if mstate is None or not mstate[1]:
                dragging = False
                drag_win = None
            else:
                (mx, my), _ = mstate
                dx = mx - drag_start_mouse[0]
                dy = my - drag_start_mouse[1]
                drag_win.setFrameOrigin_((drag_start_origin[0] + dx, drag_start_origin[1] + dy))

        state = _read_state(path)
        if state.get("quit"):
            running = False
        mode = state.get("mode", "idle")
        # Self-correct the toggle knob's own visual position when the
        # backend has moved PAST "listening" -- it only flips on a CLICK
        # this process sees itself, but recording can now also end on its
        # OWN (silence auto-detected, see cli.voice_io.MicRecorder) with
        # no click at all; without this the knob would keep showing "on"
        # even after the backend had already moved on to thinking/speaking.
        #
        # Regression this directly fixes: diagnosed live -- checking just
        # "mode != listening" (instead of an actual TRANSITION out of it)
        # fired on the very first frame right after a click too, since the
        # backend process takes a moment to catch up and update its own
        # mode to "listening" -- that brief, completely normal lag looked
        # identical to "stale knob needs resetting" and undid every click
        # instantly, before the backend ever got a chance to see it.
        if prev_mode == "listening" and mode != "listening" and listening:
            listening = False
            _write_control(control_path, listening)
        prev_mode = mode
        amplitude = max(0.0, min(1.0, float(state.get("amplitude", 0.0))))
        intensity = MODE_INTENSITY.get(mode, MODE_INTENSITY["idle"])

        dt = 1.0 / 30.0
        speed_mult = 1.5 if mode == "listening" else 1.0
        for i, (_, _, _, spin_speed, spin_dir, _) in enumerate(_RINGS):
            phases[i] += dt * math.radians(spin_speed) * spin_dir * speed_mult

        breathe = (math.sin(t * 1.3) + 1) / 2
        if mode == "speaking":
            bump = max(bump * 0.80, amplitude)
        else:
            bump *= 0.85

        # glClear ignores the viewport (it clears the whole framebuffer
        # regardless), so do it once per frame against the full window
        # before narrowing the viewport down to the circle's own region.
        glViewport(0, 0, WIN_W, WIN_H)
        glClearColor(0.015, 0.025, 0.04, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # The circle's own 3D pass + its bezel overlay render into the
        # BOTTOM SIZE x SIZE region of the window (GL viewport y is
        # bottom-up, so (0,0,SIZE,SIZE) is the window's bottom) -- the
        # control plate above it gets its own separate viewport further
        # down, after this one.
        glViewport(0, 0, SIZE, SIZE)
        glLoadIdentity()
        # Real 3D depth without abandoning the reference's flat/face-on
        # look: camera sits back on +Z looking at the ring stack, with a
        # slow, SUBTLE orbit (not a dramatic tilt) so parallax is visible
        # as it spins -- proof this is genuine geometry, not a 2D sprite.
        orbit = math.radians(6) * math.sin(t * 0.15)
        glTranslatef(0.0, 0.0, -7.5)
        glRotatef(math.degrees(orbit), 0, 1, 0)
        glRotatef(4, 1, 0, 0)

        for i, entry in enumerate(_RINGS):
            glPushMatrix()
            _draw_ring(entry, phases[i], intensity, bump)
            glPopMatrix()
        _center_glow(intensity)
        _center_light(mode, intensity, bump, t)

        # 2D screen-space overlay pass -- the lens-flare "reflection" (additive,
        # on top of the glowing HUD) and then the opaque metal bezel (on top of
        # THAT, cropping the HUD's outer edge like a physical window frame).
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, SIZE, SIZE, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        pulse = 0.75 + 0.25 * (math.sin(t * 1.7) + 1) / 2
        _lens_flare_overlay(SIZE, intensity, pulse)

        glDisable(GL_BLEND)
        _draw_metal_frame(SIZE, BEZEL)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        # Control plate pass -- its own viewport (the TOP PLATE_HEIGHT
        # rows of the window) and its own 2D ortho projection in local
        # plate coordinates (0,0)=plate's top-left -- same convention as
        # window/mouse coordinates, since the plate IS the window's top
        # strip (see _toggle_center's own docstring).
        glViewport(0, SIZE, SIZE, PLATE_HEIGHT)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, WIN_W, PLATE_HEIGHT, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        _draw_control_plate(WIN_W, PLATE_HEIGHT, t)
        _draw_toggle_switch(listening, intensity, t)

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        pygame.display.flip()
        clock.tick(30)
        t += dt

    try:
        control_path.unlink()
    except OSError:
        pass
    pygame.quit()


if __name__ == "__main__":
    main(sys.argv[1])
