"""
Micro-shell output panel for jarvis-code's voice assistant mode.

Per the user's explicit request: voice-query output should NOT go to the
main terminal (which stays free for normal typed REPL use -- the voice
toggle only gates whether spoken queries get PROCESSED, it doesn't take
over the prompt) -- instead it's shown here, as a VERTICAL metal bar
flush against the LEFT edge of the orb's circle UI, always visible as a
narrow strip; clicking it slides a log-text panel out further to the
left (and clicking again slides it back in), anchored so the bar itself
never moves regardless of how wide the revealed content area is.

Plain pygame 2D (no OpenGL) -- this is just text + flat-shaded rectangles.
The slide is implemented as incremental pygame.display.set_mode() calls
across several animation frames (growing/shrinking the window's WIDTH
while keeping the bar's own position pinned via SDL_VIDEO_WINDOW_POS)
rather than smoothly moving an existing window -- pygame/SDL has no
portable "move this window" call after creation, but resizing-in-place
already works, and calling it every animation frame produces the same
visual "sliding drawer" effect.

Communication (one-way, this process only READS):
  <log_path>         -- plain text, UTF-8, append-only; this window tails
                         it and shows the last lines that fit.
  <log_path>.control -- JSON {"quit": bool}, same polling pattern as
                         cli.voice_orb_window's own state file.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pygame

BAR_W = 24             # always-visible vertical metal bar width
TEXT_W = 260           # default log-text area width, revealed when expanded
MIN_TEXT_W = 140       # minimum resizable log-text area width
RESIZE_EDGE_W = 8      # left-edge horizontal resize grip width
HEADER_H = 24          # top header strip height (drag handle + copy button)
TEXT_PAD_X = 8
ROW_H = 13
WIN_H = 236            # matches cli.voice_orb_window.WIN_H for visual alignment
GAP = 10               # px between the bar and the orb window

SLIDE_SECONDS = 0.22
FPS = 30
SLIDE_STEPS = max(1, int(SLIDE_SECONDS * FPS))

BG = (6, 9, 13)
HEADER_BG = (12, 18, 26)
BAR_DARK = (14, 15, 17)
BAR_MID = (32, 34, 38)
TEXT_COLOR = (150, 220, 235)
HANDLE_COLOR = (90, 170, 195)
RESIZE_HINT_COLOR = (48, 86, 106)
RESIZE_ACTIVE_COLOR = (100, 190, 215)
SEL_BG = (42, 92, 128)
SEL_TEXT_COLOR = (232, 248, 255)
BTN_BG = (24, 38, 50)
BTN_HOVER_BG = (38, 62, 80)
BTN_BORDER = (72, 128, 154)

MAX_LINES = 500
DRAG_THRESHOLD_PX = 5.0
DOUBLE_CLICK_SECONDS = 0.35
COPY_FEEDBACK_SECONDS = 1.2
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
    """Replace this process's Dock/app-switcher icon with jarvis_icon.png.

    Kept self-contained (instead of importing from cli.voice_orb_window)
    because jarvis_code.py launches this file directly as a standalone
    script, where a relative import silently fails and leaves macOS
    showing the default yellow pygame snake icon -- and also avoids
    pulling PyOpenGL into this plain 2D process."""
    try:
        from AppKit import NSApp, NSImage
        if not icon_path.is_file():
            return
        image = NSImage.alloc().initWithContentsOfFile_(str(icon_path))
        if image is not None:
            NSApp.setApplicationIconImage_(image)
    except Exception:
        pass


def _read_quit(control_path: Path) -> bool:
    try:
        return bool(json.loads(control_path.read_text()).get("quit"))
    except Exception:
        return False


def _tail_lines(log_path: Path, max_lines: int = MAX_LINES) -> list[str]:
    try:
        text = log_path.read_text(errors="replace")
    except Exception:
        return []
    return text.splitlines()[-max_lines:]


def _orb_position(orb_win_w: int, orb_win_h: int, orb_margin: int) -> tuple[int, int]:
    info = pygame.display.Info()
    screen_w, screen_h = info.current_w, info.current_h
    orb_x = max(0, screen_w - orb_win_w - orb_margin)
    orb_y = max(0, screen_h - orb_win_h - orb_margin)
    return orb_x, orb_y


def _ease_out(frac: float) -> float:
    return 1 - (1 - frac) ** 2


def _screen_height() -> float | None:
    """Global Cocoa primary display height for top-down <-> bottom-up conversion."""
    try:
        from AppKit import NSScreen
        screens = NSScreen.screens()
        if screens:
            return float(screens[0].frame().size.height)
        return float(NSScreen.mainScreen().frame().size.height)
    except Exception:
        return None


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


def _focus_window(title: str) -> None:
    """Make `title` the active key window so Cmd+C/Cmd+A reach it."""
    try:
        from AppKit import NSApp
        win = _find_window(title)
        if win is not None:
            win.makeKeyAndOrderFront_(None)
            NSApp.activateIgnoringOtherApps_(True)
    except Exception:
        pass


def _copy_to_clipboard(text: str) -> bool:
    """Copy UTF-8 text to the macOS clipboard via NSPasteboard (or pbcopy)."""
    if not text:
        return False
    try:
        from AppKit import NSPasteboard, NSPasteboardTypeString
        pb = NSPasteboard.generalPasteboard()
        pb.clearContents()
        return bool(pb.setString_forType_(text, NSPasteboardTypeString))
    except Exception:
        pass
    try:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
        return True
    except Exception:
        return False


def _set_cursor(cursor_id: int) -> None:
    try:
        pygame.mouse.set_cursor(cursor_id)
    except Exception:
        pass


def _reposition(title: str, x: int, y: int) -> None:
    """Force the NSWindow's actual screen position after a resize.
    Regression this directly fixes: diagnosed live -- SDL_VIDEO_WINDOW_POS
    is only honored on the window's FIRST pygame.display.set_mode() call;
    confirmed empirically (a second set_mode() with a different env var
    value left the window's x exactly where it was, only its size
    changed) -- so every subsequent resize during the slide animation
    silently kept growing the window from its ORIGINAL left edge instead
    of the intended fixed right edge, making it visually grow rightward
    into the orb instead of leftward away from it. Cocoa's frame origin Y
    is measured from the screen's BOTTOM, not the top like pygame/SDL's
    own coordinate convention, hence the flip here."""
    try:
        screen_h = _screen_height()
        win = _find_window(title)
        if screen_h is not None and win is not None:
            frame = win.frame()
            win.setFrameOrigin_((x, screen_h - y - frame.size.height))
    except Exception:
        pass  # best-effort -- a missed reposition just means one frame briefly lags


def _set_window(width: int, x: int, y: int):
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"{x},{y}"
    # NOFRAME -- per the user's explicit request, this must look like a
    # drawer attached to the orb's own UI, not a separate app window with
    # its own native title bar/traffic-light buttons.
    screen = pygame.display.set_mode((max(width, 1), WIN_H), pygame.NOFRAME)
    _reposition("JarvisLog", x, y)
    return screen


def _wrap_line_with_joins(line: str, font: pygame.font.Font, max_width: int) -> list[tuple[str, str]]:
    """Word-wrap one log line to fit `max_width` px using real font metrics.

    Returns [(sub_text, sep_before)] where `sep_before` is:
      - "\\n" for the start of a logical line
      - " "  for a word-wrap continuation
      - ""   for a mid-word hard split
    so copying selected text across wrapped lines reconstructs clean text."""
    if not line:
        return [("", "\n")]
    words = line.split(" ")
    wrapped: list[tuple[str, str]] = []
    current = ""
    pending_sep = "\n"
    for word in words:
        candidate = f"{current} {word}".strip()
        if font.size(candidate)[0] <= max_width or not current:
            current = candidate
        else:
            wrapped.append((current, pending_sep))
            pending_sep = " "
            current = word
        while font.size(current)[0] > max_width and len(current) > 1:
            # A single word wider than the whole panel -- split it.
            lo, hi = 1, len(current)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if font.size(current[:mid])[0] <= max_width:
                    lo = mid
                else:
                    hi = mid - 1
            wrapped.append((current[:lo], pending_sep))
            pending_sep = ""
            current = current[lo:]
    wrapped.append((current, pending_sep))
    return wrapped


def _wrap_line(line: str, font: pygame.font.Font, max_width: int) -> list[str]:
    return [sub for sub, _ in _wrap_line_with_joins(line, font, max_width)]


def _visible_wrapped_rows(lines: list[str], font: pygame.font.Font, max_text_w: int,
                          visible_rows: int) -> list[tuple[str, str]]:
    """Wrap from the most recent log line backward until `visible_rows` fit."""
    if max_text_w <= 0 or visible_rows <= 0:
        return []
    rows: list[tuple[str, str]] = []
    for line in reversed(lines):
        for item in reversed(_wrap_line_with_joins(line, font, max_text_w)):
            rows.append(item)
            if len(rows) >= visible_rows:
                break
        if len(rows) >= visible_rows:
            break
    rows.reverse()
    return rows


def _char_index_at_x(text: str, font: pygame.font.Font, rel_x: float) -> int:
    """Map an x offset within `text` to the nearest character boundary."""
    if not text or rel_x <= 0:
        return 0
    prev_w = 0.0
    for i in range(1, len(text) + 1):
        w = float(font.size(text[:i])[0])
        if rel_x <= (prev_w + w) / 2.0:
            return i - 1
        prev_w = w
    return len(text)


def _hit_test_text(pos: tuple[int, int], rows: list[tuple[str, str]],
                   font: pygame.font.Font) -> tuple[int, int] | None:
    if not rows:
        return None
    row_idx = (pos[1] - HEADER_H - 2) // ROW_H
    row_idx = max(0, min(row_idx, len(rows) - 1))
    char_idx = _char_index_at_x(rows[row_idx][0], font, pos[0] - TEXT_PAD_X)
    return (row_idx, char_idx)


def _word_bounds_at(text: str, idx: int) -> tuple[int, int]:
    if not text:
        return 0, 0
    idx = max(0, min(idx, len(text) - 1))
    def _is_word(ch: str) -> bool:
        return ch.isalnum() or ch == "_"
    target_word = _is_word(text[idx])
    target_space = text[idx].isspace()
    def _same(ch: str) -> bool:
        if target_space:
            return ch.isspace()
        if target_word:
            return _is_word(ch)
        return not ch.isspace() and not _is_word(ch)
    lo = idx
    while lo > 0 and _same(text[lo - 1]):
        lo -= 1
    hi = idx + 1
    while hi < len(text) and _same(text[hi]):
        hi += 1
    return lo, hi


def _normalize_selection(sel_start: tuple[int, int] | None,
                         sel_end: tuple[int, int] | None,
                         row_count: int) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if sel_start is None or sel_end is None or row_count <= 0:
        return None
    p1, p2 = sorted((sel_start, sel_end))
    if p1 == p2:
        return None
    return p1, p2


def _extract_selected_text(rows: list[tuple[str, str]],
                           sel_start: tuple[int, int] | None,
                           sel_end: tuple[int, int] | None) -> str:
    norm = _normalize_selection(sel_start, sel_end, len(rows))
    if norm is None:
        return ""
    (r1, c1), (r2, c2) = norm
    r1 = max(0, min(r1, len(rows) - 1))
    r2 = max(0, min(r2, len(rows) - 1))
    c1 = max(0, min(c1, len(rows[r1][0])))
    c2 = max(0, min(c2, len(rows[r2][0])))
    if (r1, c1) == (r2, c2):
        return ""
    if r1 == r2:
        return rows[r1][0][c1:c2]
    parts = [rows[r1][0][c1:]]
    for r in range(r1 + 1, r2):
        text, sep = rows[r]
        parts.append(sep + text)
    if c2 > 0:
        text_last, sep_last = rows[r2]
        parts.append(sep_last + text_last[:c2])
    return "".join(parts)


def _rows_to_text(rows: list[tuple[str, str]]) -> str:
    if not rows:
        return ""
    parts = [rows[0][0]]
    for text, sep in rows[1:]:
        parts.append(sep + text)
    return "".join(parts)


def _copy_button_rect(text_area_w: int) -> pygame.Rect | None:
    if text_area_w < 110:
        return None
    btn_w, btn_h = 48, 16
    return pygame.Rect(text_area_w - btn_w - 6, (HEADER_H - btn_h) // 2, btn_w, btn_h)


def _draw(screen: pygame.Surface, width: int, wrapped_rows: list[tuple[str, str]],
          font: pygame.font.Font, *,
          sel_start: tuple[int, int] | None = None,
          sel_end: tuple[int, int] | None = None,
          resize_active: bool = False,
          copy_hovered: bool = False,
          copied_flash: bool = False) -> None:
    screen.fill(BG)
    bar_x0 = width - BAR_W  # the bar is always the RIGHTMOST BAR_W px of this window

    # Vertical brushed-metal bar -- horizontal gradient bands across its
    # own narrow width (a simple left/right shading), full window height.
    for i in range(BAR_W):
        frac = i / BAR_W
        shade = 0.45 + 0.55 * (1 - abs(frac - 0.35))
        c = tuple(int(BAR_DARK[k] + (BAR_MID[k] - BAR_DARK[k]) * shade) for k in range(3))
        pygame.draw.line(screen, c, (bar_x0 + i, 0), (bar_x0 + i, WIN_H))
    pygame.draw.line(screen, (5, 6, 7), (bar_x0, 0), (bar_x0, WIN_H), 1)

    # Grab-handle marks, centered on the bar.
    cy = WIN_H // 2
    for dy in (-10, 0, 10):
        pygame.draw.line(screen, HANDLE_COLOR, (bar_x0 + 6, cy + dy), (bar_x0 + BAR_W - 6, cy + dy), 2)

    # Log text area -- whatever width is revealed to the LEFT of the bar.
    text_area_w = bar_x0
    if text_area_w > 10:
        # Subtle header bar (doubles as an obvious drag handle when expanded).
        pygame.draw.rect(screen, HEADER_BG, (0, 0, text_area_w, HEADER_H))
        pygame.draw.line(screen, (28, 42, 54), (0, HEADER_H - 1), (text_area_w, HEADER_H - 1), 1)
        label = font.render("JARVIS LOG", True, TEXT_COLOR)
        screen.blit(label, (TEXT_PAD_X, (HEADER_H - label.get_height()) // 2))

        copy_rect = _copy_button_rect(text_area_w)
        if copy_rect is not None:
            pygame.draw.rect(screen, BTN_HOVER_BG if copy_hovered else BTN_BG, copy_rect, border_radius=3)
            pygame.draw.rect(screen, BTN_BORDER, copy_rect, width=1, border_radius=3)
            btn_text = "COPIED" if copied_flash else "COPY"
            btn_surf = font.render(btn_text, True, SEL_TEXT_COLOR if copied_flash else TEXT_COLOR)
            screen.blit(btn_surf, (copy_rect.centerx - btn_surf.get_width() // 2,
                                   copy_rect.centery - btn_surf.get_height() // 2))

        # Left-edge width resize indicator strip.
        edge_color = RESIZE_ACTIVE_COLOR if resize_active else RESIZE_HINT_COLOR
        edge_w = 3 if resize_active else 2
        pygame.draw.line(screen, edge_color, (0, 0), (0, WIN_H), edge_w)

        norm = _normalize_selection(sel_start, sel_end, len(wrapped_rows))
        for i, (sub, _) in enumerate(wrapped_rows):
            y = HEADER_H + 2 + i * ROW_H
            if norm is not None:
                (r1, c1), (r2, c2) = norm
                if r1 <= i <= r2:
                    sc = c1 if i == r1 else 0
                    ec = c2 if i == r2 else len(sub)
                    sc = max(0, min(sc, len(sub)))
                    ec = max(0, min(ec, len(sub)))
                    if ec > sc:
                        x0 = TEXT_PAD_X + font.size(sub[:sc])[0]
                        x1 = TEXT_PAD_X + font.size(sub[:ec])[0]
                        pygame.draw.rect(screen, SEL_BG, (x0, y, max(2, x1 - x0), ROW_H))
            surf_line = font.render(sub, True, TEXT_COLOR)
            screen.blit(surf_line, (TEXT_PAD_X, y))


def main(log_path_str: str, orb_win_w: int, orb_win_h: int, orb_margin: int) -> None:
    log_path = Path(log_path_str)
    control_path = Path(log_path_str + ".control")

    pygame.init()
    pygame.display.set_caption("JarvisLog")
    _set_window_icon()
    font = pygame.font.SysFont("menlo", 10) or pygame.font.Font(None, 12)

    orb_x, orb_y = _orb_position(orb_win_w, orb_win_h, orb_margin)
    # Fixed anchor: the bar's own right edge (and top edge). Starts flush
    # against the orb's left edge with a small gap, and updates whenever
    # the user drags this window so expand/collapse always slides leftward
    # from the bar's current location rather than snapping back.
    right_edge = orb_x - GAP
    top_y = orb_y

    expanded = False
    text_w = TEXT_W
    width = BAR_W
    slide_start_width = BAR_W
    target_width = BAR_W
    anim_step = SLIDE_STEPS  # already "arrived" at start

    screen = _set_window(width, right_edge - width, top_y)
    # Set the Dock/app-switcher icon AFTER the first set_mode() so SDL's
    # window init cannot override it back to the default pygame snake.
    _set_app_icon()
    clock = pygame.time.Clock()

    # Interaction modes: None | "bar_press" | "move_drag" | "resize" | "select"
    interaction: str | None = None
    press_win = None
    press_mouse: tuple[float, float] | None = None
    press_origin: tuple[float, float] | None = None
    resize_start_x = 0.0
    resize_start_width = width

    sel_start: tuple[int, int] | None = None
    sel_end: tuple[int, int] | None = None
    last_click_time = 0.0
    last_click_pos: tuple[int, int] = (-100, -100)
    copied_until = 0.0
    last_cursor = pygame.SYSTEM_CURSOR_ARROW

    last_mtime = 0.0
    lines: list[str] = []
    wrapped_rows: list[tuple[str, str]] = []
    running = True
    while running:
        visible_rows = max(1, (WIN_H - HEADER_H - 4) // ROW_H)
        bar_x0 = width - BAR_W
        max_text_w = max(MIN_TEXT_W, bar_x0 - TEXT_PAD_X * 2)
        wrapped_rows = _visible_wrapped_rows(lines, font, max_text_w, visible_rows)
        copy_rect = _copy_button_rect(bar_x0)
        now = time.monotonic()

        def _toggle_drawer() -> None:
            nonlocal expanded, slide_start_width, target_width, anim_step
            expanded = not expanded
            slide_start_width = width
            target_width = BAR_W + text_w if expanded else BAR_W
            anim_step = 0

        def _perform_copy() -> None:
            nonlocal copied_until
            selected = _extract_selected_text(wrapped_rows, sel_start, sel_end)
            payload = selected if selected else _rows_to_text(wrapped_rows)
            if _copy_to_clipboard(payload):
                copied_until = time.monotonic() + COPY_FEEDBACK_SECONDS

        def _begin_move_drag(mode: str) -> None:
            nonlocal interaction, press_win, press_mouse, press_origin
            interaction = mode
            press_win = _find_window("JarvisLog")
            mstate = _mouse_screen_state()
            if press_win is not None and mstate is not None:
                origin = press_win.frame().origin
                press_mouse = mstate[0]
                press_origin = (float(origin.x), float(origin.y))
            else:
                press_mouse = None
                press_origin = None

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                mods = e.mod
                cmd_or_ctrl = bool(mods & (pygame.KMOD_META | pygame.KMOD_CTRL))
                if cmd_or_ctrl and e.key == pygame.K_c:
                    _perform_copy()
                elif cmd_or_ctrl and e.key == pygame.K_a and expanded and wrapped_rows:
                    sel_start = (0, 0)
                    sel_end = (len(wrapped_rows) - 1, len(wrapped_rows[-1][0]))
                elif e.key == pygame.K_ESCAPE:
                    sel_start = None
                    sel_end = None
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                px, py = e.pos
                if px >= bar_x0:
                    _begin_move_drag("bar_press")
                elif copy_rect is not None and copy_rect.collidepoint(e.pos):
                    _perform_copy()
                    interaction = None
                elif px <= RESIZE_EDGE_W and bar_x0 > 10:
                    mstate = _mouse_screen_state()
                    if mstate is not None:
                        interaction = "resize"
                        resize_start_x = mstate[0][0]
                        resize_start_width = width
                        anim_step = SLIDE_STEPS
                        sel_start = None
                        sel_end = None
                elif py < HEADER_H:
                    _focus_window("JarvisLog")
                    _begin_move_drag("move_drag")
                elif bar_x0 > 10:
                    _focus_window("JarvisLog")
                    hit = _hit_test_text(e.pos, wrapped_rows, font)
                    is_double = (
                        (now - last_click_time) <= DOUBLE_CLICK_SECONDS
                        and math.hypot(px - last_click_pos[0], py - last_click_pos[1]) <= 6
                    )
                    last_click_time = now
                    last_click_pos = e.pos
                    if is_double and hit is not None:
                        r_idx, c_idx = hit
                        lo, hi = _word_bounds_at(wrapped_rows[r_idx][0], c_idx)
                        sel_start = (r_idx, lo)
                        sel_end = (r_idx, hi)
                        interaction = None
                    else:
                        sel_start = hit
                        sel_end = hit
                        interaction = "select"
            elif e.type == pygame.MOUSEMOTION:
                if interaction == "select" and bar_x0 > 10:
                    sel_end = _hit_test_text(e.pos, wrapped_rows, font)
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                if interaction == "bar_press":
                    _toggle_drawer()
                interaction = None
                press_win = None

        # Continuous drag tracking via global Cocoa screen coordinates.
        if interaction in ("bar_press", "move_drag"):
            if press_win is not None and press_mouse is not None and press_origin is not None:
                mstate = _mouse_screen_state()
                if mstate is None or not mstate[1]:
                    if interaction == "bar_press":
                        _toggle_drawer()
                    interaction = None
                    press_win = None
                else:
                    (mx, my), _ = mstate
                    dx = mx - press_mouse[0]
                    dy = my - press_mouse[1]
                    if interaction == "bar_press" and math.hypot(dx, dy) >= DRAG_THRESHOLD_PX:
                        interaction = "move_drag"
                    if interaction == "move_drag":
                        new_x = press_origin[0] + dx
                        new_y = press_origin[1] + dy
                        press_win.setFrameOrigin_((new_x, new_y))
                        frame = press_win.frame()
                        right_edge = int(round(new_x + frame.size.width))
                        screen_h = _screen_height()
                        if screen_h is not None:
                            top_y = int(round(screen_h - new_y - frame.size.height))
        elif interaction == "resize":
            mstate = _mouse_screen_state()
            if mstate is None or not mstate[1]:
                interaction = None
            else:
                mx = mstate[0][0]
                max_total_w = max(BAR_W + MIN_TEXT_W, right_edge - 8)
                desired_w = int(round(resize_start_width - (mx - resize_start_x)))
                new_w = max(BAR_W + MIN_TEXT_W, min(max_total_w, desired_w))
                if new_w != width:
                    width = new_w
                    text_w = width - BAR_W
                    target_width = width
                    expanded = True
                    screen = _set_window(width, right_edge - width, top_y)
        elif interaction == "select":
            mstate = _mouse_screen_state()
            if mstate is None or not mstate[1]:
                interaction = None

        if _read_quit(control_path):
            running = False

        if anim_step < SLIDE_STEPS and interaction not in ("move_drag", "resize"):
            anim_step += 1
            frac = _ease_out(anim_step / SLIDE_STEPS)
            width = int(round(slide_start_width + (target_width - slide_start_width) * frac))
            screen = _set_window(width, right_edge - width, top_y)

        # Pause log replacement only while actively dragging a selection so text
        # cannot jump underneath the user's cursor mid-drag.
        if interaction != "select":
            try:
                mtime = log_path.stat().st_mtime
            except OSError:
                mtime = 0.0
            if mtime != last_mtime:
                last_mtime = mtime
                lines = _tail_lines(log_path)

        # Refresh wrapped rows after any resize/reload before rendering.
        bar_x0 = width - BAR_W
        max_text_w = max(MIN_TEXT_W, bar_x0 - TEXT_PAD_X * 2)
        wrapped_rows = _visible_wrapped_rows(lines, font, max_text_w, visible_rows)
        copy_rect = _copy_button_rect(bar_x0)

        # Hover cursor feedback.
        mouse_pos = pygame.mouse.get_pos()
        resize_hover = bar_x0 > 10 and mouse_pos[0] <= RESIZE_EDGE_W
        copy_hover = copy_rect is not None and copy_rect.collidepoint(mouse_pos)
        text_hover = (
            bar_x0 > 10 and mouse_pos[0] > RESIZE_EDGE_W and mouse_pos[0] < bar_x0
            and mouse_pos[1] >= HEADER_H
        )
        if interaction == "resize" or resize_hover:
            desired_cursor = pygame.SYSTEM_CURSOR_SIZEWE
        elif interaction == "select" or text_hover:
            desired_cursor = pygame.SYSTEM_CURSOR_IBEAM
        else:
            desired_cursor = pygame.SYSTEM_CURSOR_ARROW
        if desired_cursor != last_cursor:
            _set_cursor(desired_cursor)
            last_cursor = desired_cursor

        _draw(
            screen, width, wrapped_rows, font,
            sel_start=sel_start, sel_end=sel_end,
            resize_active=(interaction == "resize" or resize_hover),
            copy_hovered=copy_hover,
            copied_flash=(now < copied_until),
        )
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    # argv: log_path orb_win_w orb_win_h orb_margin
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
