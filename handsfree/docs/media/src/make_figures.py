"""Draw the README figures: black on white, no colour.

    python3 docs/media/src/make_figures.py

Writes PNGs and GIFs into docs/media/mono/. Needs Pillow and macOS system
fonts (Helvetica Neue, Menlo). The diagrams are illustrations of how
Handsfree works; the screen recordings in the same folder are the real app.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "mono"
OUT.mkdir(exist_ok=True)

SS = 2  # supersampling: draw at 2x, shrink for smooth edges
INK, MID, SOFT, LINE, PAPER = 0, 110, 165, 215, 255

_fonts = {}


def font(size, bold=False, mono=False):
    key = (size, bold, mono)
    if key not in _fonts:
        if mono:
            _fonts[key] = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size * SS, index=1 if bold else 0)
        else:
            _fonts[key] = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size * SS, index=1 if bold else 0)
    return _fonts[key]


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.img = Image.new("L", (w * SS, h * SS), PAPER)
        self.d = ImageDraw.Draw(self.img)

    def box(self, x, y, w, h, r=14, fill=PAPER, outline=INK, width=2, dash=False):
        xy = [x * SS, y * SS, (x + w) * SS, (y + h) * SS]
        if dash:
            self.d.rounded_rectangle(xy, r * SS, fill=fill)
            self._dashed_rect(x, y, w, h, outline, width)
        else:
            self.d.rounded_rectangle(xy, r * SS, fill=fill, outline=outline, width=width * SS)

    def _dashed_rect(self, x, y, w, h, color, width, on=10, off=8):
        for (x0, y0, x1, y1) in [(x, y, x + w, y), (x, y + h, x + w, y + h), (x, y, x, y + h), (x + w, y, x + w, y + h)]:
            self.dashed(x0, y0, x1, y1, color, width, on, off)

    def dashed(self, x0, y0, x1, y1, color=INK, width=2, on=10, off=8):
        length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 or 1
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        t = 0.0
        while t < length:
            e = min(t + on, length)
            self.line(x0 + dx * t, y0 + dy * t, x0 + dx * e, y0 + dy * e, color, width)
            t += on + off

    def line(self, x0, y0, x1, y1, color=INK, width=2):
        self.d.line([x0 * SS, y0 * SS, x1 * SS, y1 * SS], fill=color, width=width * SS)

    def arrow(self, x0, y0, x1, y1, color=INK, width=2, head=10):
        self.line(x0, y0, x1, y1, color, width)
        length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 or 1
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        px, py = -uy, ux
        pts = [(x1, y1), (x1 - ux * head + px * head * 0.55, y1 - uy * head + py * head * 0.55),
               (x1 - ux * head - px * head * 0.55, y1 - uy * head - py * head * 0.55)]
        self.d.polygon([(a * SS, b * SS) for a, b in pts], fill=color)

    def check(self, x, y, size=12, color=INK, width=3):
        self.d.line([((x - size) * SS, y * SS), ((x - size * 0.35) * SS, (y + size * 0.65) * SS),
                     ((x + size) * SS, (y - size * 0.7) * SS)], fill=color, width=width * SS, joint="curve")

    def cross(self, x, y, size=8, color=INK, width=3):
        self.line(x - size, y - size, x + size, y + size, color, width)
        self.line(x - size, y + size, x + size, y - size, color, width)

    def dot(self, x, y, r, fill=INK):
        self.d.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=fill)

    def text(self, x, y, s, size=20, bold=False, mono=False, fill=INK, anchor="la"):
        self.d.text((x * SS, y * SS), s, font=font(size, bold, mono), fill=fill, anchor=anchor)

    def width_of(self, s, size=20, bold=False, mono=False):
        return self.d.textlength(s, font=font(size, bold, mono)) / SS

    def wrap(self, x, y, s, max_w, size=18, fill=MID, gap=1.45, bold=False):
        words, line_ = s.split(), ""
        for wd in words:
            trial = (line_ + " " + wd).strip()
            if self.width_of(trial, size, bold) > max_w and line_:
                self.text(x, y, line_, size, bold, fill=fill)
                y += size * gap
                line_ = wd
            else:
                line_ = trial
        if line_:
            self.text(x, y, line_, size, bold, fill=fill)
            y += size * gap
        return y

    def pill(self, x, y, s, size=17, filled=False, mono=False, pad=16, h=None):
        w = self.width_of(s, size, mono=mono) + pad * 2
        h = h or size * 2.1
        self.box(x, y, w, h, r=h / 2, fill=INK if filled else PAPER, outline=INK, width=2)
        self.text(x + w / 2, y + h / 2, s, size, mono=mono, fill=PAPER if filled else INK, anchor="mm")
        return w

    def frame(self):
        return self.img.resize((self.w, self.h), Image.LANCZOS)

    def save(self, name):
        self.frame().save(OUT / name, optimize=True)


def save_gif(frames, name, ms):
    """frames: list of (image, hold_count)."""
    imgs, durs = [], []
    for im, hold in frames:
        if imgs and im.tobytes() == imgs[-1].tobytes():
            durs[-1] += ms * hold
            continue
        imgs.append(im)
        durs.append(ms * hold)
    imgs[0].save(OUT / name, save_all=True, append_images=imgs[1:], duration=durs, loop=0, optimize=True, disposal=1)


# --------------------------------------------------------------------- hero

def hero():
    c = Canvas(1600, 520)
    c.text(800, 150, "Handsfree", 92, bold=True, anchor="mm")
    c.text(800, 240, "Control your computer and your home with one command.", 32, anchor="mm")
    c.text(800, 288, "Every model runs on your own machine. It asks before it acts, and proves what it did.", 24, fill=MID, anchor="mm")
    chips = ["100% local · AMD Lemonade", "Voice or typed", "English + Deutsch", "Asks before it acts", "Replayable audit log"]
    widths = [c.width_of(s, 19) + 36 for s in chips]
    gap = 16
    x = 800 - (sum(widths) + gap * (len(chips) - 1)) / 2
    for i, s in enumerate(chips):
        c.pill(x, 370, s, 19, filled=(i == 0), pad=18, h=44)
        x += widths[i] + gap
    c.line(560, 470, 1040, 470, LINE, 2)
    c.save("hero.png")


# ------------------------------------------------------------------ problem

def problem():
    c = Canvas(1600, 760)
    c.text(80, 70, "The problem", 40, bold=True)
    c.text(80, 120, "The people who need computer automation most are the ones today's agents serve worst.", 22, fill=MID)
    cards = [
        ("01", "A mouse and keyboard shut people out",
         "Low vision, tremor and RSI turn small tasks such as opening an app, filling a form or reading a page into hard work. Many people need help to use their own computer."),
        ("02", "AI agents send your screen to the cloud",
         "Most computer agents upload screenshots, files and voice to a remote model. For a home, a nursery camera or a work laptop, that is a privacy cost many people can't accept."),
        ("03", "They act first and can't show their work",
         "An agent that clicks the wrong button can send, pay or delete before you notice. Afterwards there is no reliable record of what it did, or why."),
    ]
    x = 80
    for n, title, body in cards:
        c.box(x, 180, 460, 380, r=18, outline=INK, width=2)
        c.text(x + 32, 214, n, 44, bold=True, mono=True)
        y = c.wrap(x + 32, 290, title, 396, size=26, fill=INK, bold=True, gap=1.25)
        c.wrap(x + 32, y + 14, body, 396, size=19, fill=MID)
        x += 500
    c.box(80, 600, 1460, 100, r=18, fill=INK, outline=INK)
    c.text(120, 650, "Handsfree:", 26, bold=True, fill=PAPER, anchor="lm")
    c.text(270, 650, "every model on your machine  ·  risky actions wait for your OK  ·  a hash-chained log you can replay",
           22, fill=PAPER, anchor="lm")
    c.save("problem.png")


# ------------------------------------------------------------------ cascade

STAGES = [
    ("Your shortcuts", "exact phrases you set", "no model"),
    ("Grammar", "built-in rules, EN + DE", "no model, ~0.3 ms"),
    ("Embeddings", "match by meaning", "tiny model"),
    ("Router", "act, chat or unclear?", "small model"),
    ("Planner", "plans the steps", "large model"),
]
EXAMPLES = [
    ('"start my day"', 0, "Opens Calendar and Mail: your own shortcut"),
    ('"open notes"', 1, "Opens Notes: grammar, no model at all"),
    ('"begin my morning"', 2, 'Matched "start my day" by meaning'),
    ('"find a vegan recipe and save it to Notes"', 4, "The planner works it out, one checked step at a time"),
]


def cascade():
    W, H = 1600, 660
    bx, bw, by, bh, gap = 70, 270, 200, 150, 24
    frames = []

    def draw(req, typed, active, hit, result):
        c = Canvas(W, H)
        c.text(70, 56, "Each request takes the cheapest path that works", 30, bold=True)
        c.box(70, 104, 1460, 58, r=29, outline=INK, width=2)
        c.text(100, 133, "›", 30, bold=True, anchor="lm")
        c.text(130, 133, req[:typed], 24, mono=True, anchor="lm")
        if typed < len(req):
            cx_ = 130 + c.width_of(req[:typed], 24, mono=True) + 3
            c.box(cx_, 119, 12, 28, r=2, fill=INK, outline=INK, width=1)
        for i, (name, desc, cost) in enumerate(STAGES):
            x = bx + i * (bw + gap)
            is_hit = hit is not None and i == hit
            passed = active is not None and i < active
            fill = INK if is_hit else PAPER
            fg = PAPER if is_hit else INK
            c.box(x, by, bw, bh, r=16, fill=fill, outline=INK if (is_hit or i == active) else SOFT,
                  width=3 if i == active else 2)
            c.text(x + 22, by + 44, f"{i + 1}", 18, bold=True, mono=True, fill=fg if is_hit else MID, anchor="ls")
            c.text(x + 50, by + 44, name, 24, bold=True, fill=fg, anchor="ls")
            c.text(x + 22, by + 80, desc, 18, fill=(PAPER if is_hit else MID))
            c.text(x + 22, by + 120, cost, 16, mono=True, fill=(PAPER if is_hit else SOFT))
            if passed and not is_hit:
                c.line(x + bw - 36, by + 36, x + bw - 20, by + 36, SOFT, 3)
            if is_hit:
                c.check(x + bw - 30, by + 36, 11, PAPER, 3)
            if i < len(STAGES) - 1:
                c.arrow(x + bw + 2, by + bh / 2, x + bw + gap - 2, by + bh / 2, SOFT if not passed else INK, 2, 8)
            # cost bar
            bar = 10 + i * 22
            c.box(x + 22, 496 - bar, bw - 44, bar, r=4, fill=INK if is_hit else LINE, outline=INK if is_hit else LINE, width=1)
        c.text(70, 520, "compute per request  →", 16, mono=True, fill=SOFT, anchor="ls")
        if result:
            c.box(70, 556, 1460, 64, r=14, fill=PAPER, outline=INK, width=2)
            c.text(100, 588, result, 22, anchor="lm")
        return c.frame()

    for req, hit, result in EXAMPLES:
        for t in range(0, len(req) + 1, 3):
            frames.append((draw(req, t, None, None, None), 1))
        frames.append((draw(req, len(req), None, None, None), 3))
        for i in range(hit + 1):
            frames.append((draw(req, len(req), i, None, None), 4))
        if hit == 4:
            frames.append((draw(req, len(req), 3, 3, "Router: act"), 6))
        frames.append((draw(req, len(req), hit, hit, result), 22))
    save_gif(frames, "cascade.gif", 90)


# -------------------------------------------------------------------- tiers

LEVELS = [
    ("T0", "Runs silently", "reading, looking"),
    ("T1", "Runs, then says it", "open, type"),
    ("T2", "Reads it back, waits", "Save, Submit, quit"),
    ("T3", "Always a key press", "auto mode never covers it"),
    ("No", "Never runs", "payments, cards, passwords"),
]
ACTIONS = [
    ('"what app am I in?"', 0, "Answered. Nothing to confirm."),
    ('"open calculator"', 1, '"Opened Calculator."'),
    ('"quit Spotify"', 2, '"Quit Spotify? Press Enter or say yes."'),
    ('"click Pay now"', 4, "Refused. Payments are never automated."),
]


def tiers():
    W, H = 1600, 640
    lx, lw, ly, lh, gap = 70, 270, 250, 170, 24
    frames = []

    def draw(action, t, land, msg, waiting):
        c = Canvas(W, H)
        c.text(70, 56, "The level comes from the action, and the kernel decides, not the model", 30, bold=True)
        chip_w = c.width_of(action, 22, mono=True) + 40
        tx = lx + land * (lw + gap) + lw / 2
        cx = 800 + (tx - 800) * t
        cy = 130 + (ly - 70 - 130) * t
        c.box(cx - chip_w / 2, cy, chip_w, 48, r=24, fill=INK, outline=INK)
        c.text(cx, cy + 24, action, 22, mono=True, fill=PAPER, anchor="mm")
        for i, (lvl, what, ex) in enumerate(LEVELS):
            x = lx + i * (lw + gap)
            on = t >= 1 and i == land
            c.box(x, ly, lw, lh, r=16, fill=INK if on else PAPER, outline=INK, width=3 if on else 2,
                  dash=(lvl == "No" and not on))
            fg = PAPER if on else INK
            c.text(x + 24, ly + 48, lvl, 34, bold=True, mono=True, fill=fg, anchor="ls")
            c.text(x + 24, ly + 96, what, 22, bold=True, fill=fg, anchor="ls")
            c.text(x + 24, ly + 134, ex, 17, fill=PAPER if on else MID, anchor="ls")
        c.line(lx, ly + lh + 40, lx + 5 * lw + 4 * gap, ly + lh + 40, LINE, 2)
        c.text(lx, ly + lh + 66, "less risk", 16, mono=True, fill=SOFT)
        c.text(lx + 5 * lw + 4 * gap, ly + lh + 66, "more risk", 16, mono=True, fill=SOFT, anchor="ra")
        if msg:
            c.box(70, 530, 1460, 66, r=14, outline=INK, width=2)
            c.text(100, 563, msg, 22, anchor="lm")
            if waiting:
                c.pill(1420, 545, "Enter", 17, filled=True)
        return c.frame()

    for action, land, msg in ACTIONS:
        for k in range(0, 11):
            frames.append((draw(action, k / 10, land, None, False), 1))
        frames.append((draw(action, 1, land, msg, land == 2), 20))
        if land == 2:
            frames.append((draw(action, 1, land, '"Quit Spotify." Approved with Enter, then done.', False), 14))
    save_gif(frames, "tiers.gif", 70)


# ------------------------------------------------------------------- replay

EVENTS = [
    ("heard", '"quit Spotify"'),
    ("proposed", "quit_app · T2"),
    ("approved", "Enter · digest a41f…"),
    ("ran", "quit_app"),
    ("checked", "Spotify closed"),
    ("said", '"Quit Spotify."'),
]
HASHES = ["9c2e", "41ab", "d07f", "e5c3", "7b18", "2fa9"]


def replay():
    W, H = 1600, 600
    bx, bw, by, bh, gap = 70, 220, 200, 170, 28
    frames = []

    def draw(n, tampered, verdict):
        c = Canvas(W, H)
        c.text(70, 56, "Every event is chained to the one before it", 30, bold=True)
        c.text(70, 100, "Change any line of the log and every hash after it stops matching.", 22, fill=MID)
        for i in range(n):
            kind, what = EVENTS[i]
            if tampered and i == 2:
                what = "auto · digest a41f…"
            x = bx + i * (bw + gap)
            bad = tampered and i >= 2
            c.box(x, by, bw, bh, r=14, fill=PAPER, outline=INK, width=2, dash=bad)
            c.text(x + 18, by + 34, f"#{i + 1}", 16, bold=True, mono=True, fill=MID)
            c.text(x + 18, by + 70, kind, 24, bold=True)
            c.text(x + 18, by + 104, what, 16, mono=True, fill=MID)
            h = HASHES[i] if not bad else "????"
            c.text(x + 18, by + 146, f"hash {h}…", 16, mono=True, fill=INK if not bad else SOFT)
            if tampered and i == 2:
                c.box(x - 6, by - 52, bw + 12, 38, r=19, fill=INK, outline=INK)
                c.text(x + bw / 2, by - 33, "edited by hand", 17, bold=True, fill=PAPER, anchor="mm")
            if i > 0:
                ax = x - gap
                if tampered and i >= 3:
                    c.dashed(ax + 2, by + bh / 2, x - 2, by + bh / 2, SOFT, 2, 5, 5)
                    c.cross(x - gap / 2, by + bh / 2 - 24, 6, INK, 3)
                else:
                    c.arrow(ax + 2, by + bh / 2, x - 2, by + bh / 2, INK, 2, 8)
        c.box(70, 430, 1460, 120, r=16, fill=INK if verdict else PAPER, outline=INK, width=2)
        c.text(100, 470, "$ handsfree replay", 22, mono=True, fill=PAPER if verdict else INK, anchor="lm")
        if verdict == "ok":
            c.text(100, 512, "chain intact · 6 events · kernel made the same decisions again", 22, mono=True, fill=PAPER, anchor="lm")
        elif verdict == "bad":
            c.text(100, 512, "chain broken at event #3 · the log was changed after the fact", 22, mono=True, fill=PAPER, anchor="lm")
        return c.frame()

    for n in range(1, 7):
        frames.append((draw(n, False, None), 7))
    frames.append((draw(6, False, None), 6))
    frames.append((draw(6, False, "ok"), 24))
    frames.append((draw(6, True, None), 16))
    frames.append((draw(6, True, "bad"), 30))
    save_gif(frames, "replay.gif", 100)


# ----------------------------------------------------------------- hardware

def hardware():
    c = Canvas(1600, 660)
    c.text(70, 62, "One AMD Ryzen AI PC runs every model", 30, bold=True)
    c.text(70, 104, "Served by AMD Lemonade on the machine itself. Each job goes to the engine that suits it.", 22, fill=MID)
    c.box(50, 150, 1500, 440, r=22, outline=SOFT, width=2, dash=True)
    c.text(76, 182, "this machine · no cloud · no account", 17, mono=True, fill=MID, anchor="ls")
    engines = [
        ("NPU", "XDNA 2 · always on, low power", [("Speech to text", "whisper-v3-turbo-FLM"),
                                                  ("Embeddings", "embed-gemma-300m-FLM"),
                                                  ("Router", "d3-lite-FLM")]),
        ("iGPU", "Radeon 890M", [("Planning", "Gemma-4-26B-A4B-it-GGUF"),
                                 ("Vision · baby cam", "same model")]),
        ("CPU", "Zen 5", [("Speech out", "kokoro-v1"),
                          ("Grammar + kernel", "no model, pure Rust")]),
    ]
    x = 90
    for name, sub, jobs in engines:
        c.box(x, 210, 450, 340, r=18, outline=INK, width=2)
        c.box(x, 210, 450, 86, r=18, fill=INK, outline=INK)
        c.box(x, 270, 450, 26, r=0, fill=INK, outline=INK, width=1)
        c.text(x + 28, 262, name, 34, bold=True, fill=PAPER, anchor="ls")
        c.text(x + 422, 262, sub, 16, fill=LINE, anchor="rs")
        y = 330
        for job, model in jobs:
            c.text(x + 28, y, job, 22, bold=True, anchor="ls")
            c.text(x + 28, y + 30, model, 17, mono=True, fill=MID, anchor="ls")
            y += 72
        x += 480
    c.text(70, 626, "amd-npu profile shown. The amd-gpu profile runs everything on the iGPU and CPU instead: see the table below.",
           17, fill=MID, anchor="ls")
    c.save("hardware.png")


if __name__ == "__main__":
    hero()
    problem()
    hardware()
    cascade()
    tiers()
    replay()
    for p in sorted(OUT.iterdir()):
        print(f"{p.name:20s} {p.stat().st_size // 1024:6d} KB")
