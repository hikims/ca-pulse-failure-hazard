"""Fig. 1 of the MATCOM manuscript: concept sketches of the model, one per idea, with short colour labels only
(the equations and their explanation are in the caption).

(a) a calcium pulse C moves along the cell at speed c. Under the pulse the channels on the ER membrane release
    calcium and the pump takes it back; diffusion carries calcium ahead of the front. Channels ahead of the pulse are
    available, those behind it are inactivated. The dashed box is one grid cell of length Delta x.
(b) the channels of one grid cell: N = rho Delta x two-state channels, available <-> inactivated with the rates b_H
    and a_H (binomial numbers of switches in every time step, Algorithm 1).
(c) near the fold the pulse speed q = c - c* moves in a quasi-potential with a well (stable pulse) and a barrier
    (unstable pulse); channel noise kicks it, and an escape over the barrier is a propagation failure.

Colours follow the earlier calcium slide of the author (Research/Calcium/Ca.pptx: calcium red, ER yellow) and the
seminar sketches (navy, teal, grey). Drawn at the printed size (one data unit = one PostScript point), all text set
by LaTeX with the preamble of the paper (figstyle), labels 8.5 pt, titles 9 pt; not to scale.

Every artist carries a gid "<panel>:<name>" (used to name the shapes of an editable copy).
Besides figcheck (text against lines and text) the script checks text against the round markers.
Run from paper/:  python3 make_fig1_sketch.py     -> figures/fig1_concept.pdf, .eps
"""
import os

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.text import Text

from figstyle import plt, save

# ---------------------------------------------------------------- colours
ER, MEMBRANE, CYTO, FRAME = "#f6e9b8", "#c9a43a", "#ffffff", "#b4bec4"
PULSE_FILL = "#f8d6c9"
NAVY, TEAL, RED, GREY = "#0B3C5D", "#1D7A8C", "#C1440E", "#5F6B73"
WHITE = "#ffffff"
INK = "#1b2730"
RED_TX, TEAL_TX, GREY_TX = "#9a3408", "#125864", "#47525a"
TX, TT = 8.5, 9.0                          # label and title sizes (printed points)

# ---------------------------------------------------------------- layout (printed points)
W = 384.0
PH, RH, TB, GAP = 150.0, 128.0, 15.0, 9.0  # top box, bottom boxes, title band, gap between the rows
H = TB + PH + GAP + TB + RH
TOP_Y = RH + TB + GAP                      # bottom of the top box
RW = 188.0                                 # width of each bottom box
RC_X = W - RW                              # left edge of box (c)
GROUPS = {"a": "(a) calcium pulse", "b": "(b) channels in one grid cell", "c": "(c) failure near the fold"}


def panel_of(x, y):
    """Panel of a point in figure coordinates (used when an artist has no gid)."""
    if y > RH + TB + 0.5 * GAP:
        return "a"
    return "b" if x < 0.5 * (RW + RC_X) else "c"


def lum(hexcol):
    c = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# every text colour against every fill it is placed on
for tc, bgs in ((INK, (ER, CYTO, WHITE)), (NAVY, (CYTO, WHITE)), (RED_TX, (CYTO, PULSE_FILL, WHITE)),
                (TEAL_TX, (ER, CYTO, WHITE)), (GREY_TX, (ER, CYTO, WHITE))):
    for bg in bgs:
        assert contrast(tc, bg) >= 4.5, (tc, bg, contrast(tc, bg))


# ---------------------------------------------------------------- drawing helpers (each sets the PowerPoint name)
def arrow(ax, gid, p, q, color, lw=1.0, style="-|>", ms=7.0, z=6):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, shrinkA=0.0, shrinkB=0.0,
                        zorder=z, joinstyle="miter", capstyle="butt", gid=gid)
    ax.add_patch(a)
    return a


def text(ax, gid, x, y, s, size=TX, color=INK, ha="left", va="baseline", z=8):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=z, gid=gid)


def line(ax, gid, xs, ys, color, lw=1.0, ls="-", z=5):
    return ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", dash_capstyle="butt",
                   gid=gid)[0]


def dot(ax, gid, x, y, face, edge, d=5.0, mew=0.8, z=7):
    return ax.plot([x], [y], marker="o", ms=d, mfc=face, mec=edge, mew=mew, ls="none", zorder=z, gid=gid)[0]


def box(ax, gid, x, y, w, h, fc, ec="none", lw=0.0, z=0, ls="-"):
    r = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls, gid=gid)
    ax.add_patch(r)
    return r


def frame(ax, panel, x, y, w, h):
    box(ax, panel + ":frame", x, y, w, h, fc="none", ec=FRAME, lw=0.5, z=9)


# =====================================================================================================================
# (a) the pulse along the cell
# =====================================================================================================================
MEM_Y, BASE_Y, AMP = 34.0, 62.0, 60.0      # membrane, rest level of the drawn C profile, pulse height
XP, WF, WB = 250.0, 13.0, 30.0             # peak, front and back widths of the drawn pulse
CH_DX, CH_X0 = 14.0, 11.0                  # channel spacing and first channel
CELL = (2, 3)                              # the dashed grid cell holds channels CELL[0]..CELL[1] counted from the right


def c_profile(x):
    w = np.where(x > XP, WF, WB)
    return BASE_Y + AMP * np.exp(-((x - XP) / w) ** 2)


def top(ax, oy):
    y = lambda v: oy + v                   # noqa: E731  (box coordinates -> figure coordinates)
    box(ax, "a:cytosol", 0.0, y(0.0), W, PH, fc=CYTO)
    box(ax, "a:ER", 0.0, y(0.0), W, MEM_Y, fc=ER, z=1)
    line(ax, "a:ER membrane", [0.0, W], [y(MEM_Y), y(MEM_Y)], MEMBRANE, lw=1.0, z=2)
    text(ax, "a:ER", 8.0, y(14.0), r"ER", color=INK)

    # the pulse: rest level, profile and fill
    x = np.linspace(4.0, W - 4.0, 700)
    cp = c_profile(x)
    ax.fill_between(x, y(BASE_Y), y(cp), color=PULSE_FILL, lw=0.0, zorder=2, gid="a:pulse area")
    line(ax, "a:calcium C", x, y(cp), RED, lw=1.5, z=4)
    text(ax, "a:pulse label", XP - WB * 1.55, y(BASE_Y + 0.62 * AMP), r"calcium $C$", color=RED_TX, ha="right")
    arrow(ax, "a:speed arrow", (XP - 6.0, y(BASE_Y + AMP + 12.0)), (XP + 38.0, y(BASE_Y + AMP + 12.0)), NAVY,
          lw=1.2, ms=8.0)
    text(ax, "a:speed label", XP + 42.0, y(BASE_Y + AMP + 12.0), r"speed $c$", color=NAVY, va="center")

    # diffusion ahead of the front
    yd = BASE_Y + 0.42 * AMP
    xd = XP + WF * np.sqrt(np.log(1 / 0.42)) + 5.0
    arrow(ax, "a:diffusion arrow", (xd, y(yd)), (xd + 18.0, y(yd)), RED, lw=0.9, ms=6.0)
    text(ax, "a:diffusion label", xd + 22.0, y(yd), r"diffusion", color=RED_TX, va="center")

    # channels on the membrane: available ahead of the pulse, inactivated in the wake, partly recovered far behind
    xs = np.arange(CH_X0, W, CH_DX)
    front = XP - 4.0                       # channels under the peak and ahead of it are still available
    for k, xc in enumerate(xs):
        if xc > front:
            state = "available"
        elif xc > XP - 125.0:
            state = "inactivated"
        else:
            state = "available" if k % 2 == 0 else "inactivated"
        face, name = (TEAL, "available") if state == "available" else (WHITE, "inactivated")
        dot(ax, "a:channel %d (%s)" % (k + 1, name), xc, y(MEM_Y), face, TEAL if state == "available" else GREY)
    text(ax, "a:available label", 0.5 * (front + W) - 18.0, y(14.0), r"available", color=TEAL_TX, ha="center")
    text(ax, "a:inactivated label", XP - 62.0, y(14.0), r"inactivated", color=GREY_TX, ha="center")

    # release under the front and the peak, pump under the back
    for j, xr in enumerate((XP - 1.0, XP + 13.0)):
        xr = xs[np.argmin(abs(xs - xr))]
        arrow(ax, "a:release arrow %d" % (j + 1), (xr, y(MEM_Y + 4.5)), (xr, y(BASE_Y - 3.0)), RED, lw=1.1, ms=6.0)
    text(ax, "a:release label", xs[np.argmin(abs(xs - (XP + 13.0)))] + 6.0, y(0.5 * (MEM_Y + BASE_Y) - 3.0), r"release",
         color=RED_TX)
    # the pump works between the channels: its arrows end on the membrane, half way between two channels
    for j, xr in enumerate((XP - 42.0, XP - 28.0)):
        xr = xs[np.argmin(abs(xs - xr))] + 0.5 * CH_DX
        arrow(ax, "a:pump arrow %d" % (j + 1), (xr, y(BASE_Y - 3.0)), (xr, y(MEM_Y + 0.5)), NAVY, lw=1.1, ms=6.0)
    text(ax, "a:pump label", xs[np.argmin(abs(xs - (XP - 42.0)))] + 0.5 * CH_DX - 6.0, y(0.5 * (MEM_Y + BASE_Y) - 3.0),
         r"pump", color=NAVY, ha="right")

    # one grid cell (dashed), enlarged in (b)
    c0, c1 = xs[-CELL[1]] - 0.5 * CH_DX, xs[-CELL[0]] + 0.5 * CH_DX
    box(ax, "a:grid cell (dashed)", c0, y(MEM_Y - 7.0), c1 - c0, 14.0, fc="none", ec=GREY, lw=0.8, z=8, ls=(0, (2.5, 1.5)))
    text(ax, "a:grid cell width", 0.5 * (c0 + c1), y(14.0), r"$\Delta x$", color=GREY_TX, ha="center")
    frame(ax, "a", 0.0, oy, W, PH)


# =====================================================================================================================
# (b) the channels of one grid cell
# =====================================================================================================================
def cell(ax, ox, oy):
    X = lambda v: ox + v                   # noqa: E731
    Y = lambda v: oy + v                   # noqa: E731
    box(ax, "b:background", X(0.0), Y(0.0), RW, RH, fc=CYTO)
    box(ax, "b:grid cell (dashed)", X(14.0), Y(26.0), RW - 28.0, 84.0, fc=ER, ec=GREY, lw=0.8, z=1, ls=(0, (2.5, 1.5)))
    cols = (34.0, 50.0)
    rows = (46.0, 62.0, 78.0)
    for i, cx in enumerate(cols):
        for j, cy in enumerate(rows):
            dot(ax, "b:available channel %d" % (i * 3 + j + 1), X(cx), Y(cy), TEAL, TEAL, d=7.0)
            dot(ax, "b:inactivated channel %d" % (i * 3 + j + 1), X(RW - cx), Y(cy), WHITE, GREY, d=7.0)
    text(ax, "b:available label", X(42.0), Y(94.0), r"available", color=TEAL_TX, ha="center")
    text(ax, "b:inactivated label", X(RW - 42.0), Y(94.0), r"inactivated", color=GREY_TX, ha="center")
    xa, xb = X(66.0), X(RW - 66.0)
    arrow(ax, "b:inactivation arrow", (xa, Y(70.0)), (xb, Y(70.0)), GREY, lw=1.1, ms=7.0)
    text(ax, "b:inactivation rate", 0.5 * (xa + xb), Y(74.0), r"$b_H$", color=GREY_TX, ha="center")
    arrow(ax, "b:recovery arrow", (xb, Y(54.0)), (xa, Y(54.0)), TEAL, lw=1.1, ms=7.0)
    text(ax, "b:recovery rate", 0.5 * (xa + xb), Y(58.0) - 15.5, r"$a_H$", color=TEAL_TX, ha="center")
    text(ax, "b:channel number", X(0.5 * RW), Y(10.0), r"$N=\rho\,\Delta x$ channels", ha="center")
    frame(ax, "b", ox, oy, RW, RH)


# =====================================================================================================================
# (c) escape over the barrier
# =====================================================================================================================
def escape(ax, ox, oy):
    X = lambda v: ox + v                   # noqa: E731
    Y = lambda v: oy + v                   # noqa: E731
    box(ax, "c:background", X(0.0), Y(0.0), RW, RH, fc=CYTO)
    s = np.linspace(-2.1, 2.0, 400)
    U = -s + s ** 3 / 3.0
    sx = lambda v: X(16.0 + (v + 2.15) / 4.15 * 156.0)       # noqa: E731
    uy = lambda v: Y(30.0 + (v + 1.05) / 1.75 * 66.0)        # noqa: E731
    line(ax, "c:potential curve", sx(s), uy(U), NAVY, lw=1.5, z=4)
    # axis: pulse speed
    arrow(ax, "c:speed axis", (X(14.0), Y(22.0)), (X(RW - 12.0), Y(22.0)), GREY, lw=0.8, ms=6.0)
    text(ax, "c:speed axis label", X(RW - 14.0), Y(9.0), r"pulse speed", color=GREY_TX, ha="right")
    # stable pulse (well) with the noise, unstable pulse (barrier)
    d_ball = 7.0
    xw, yw = sx(1.0), uy(-2.0 / 3.0) + 0.5 * d_ball + 0.8
    dot(ax, "c:stable pulse (ball)", xw, yw, NAVY, NAVY, d=d_ball, z=7)
    arrow(ax, "c:noise arrow", (xw - 13.0, yw + 9.0), (xw + 13.0, yw + 9.0), TEAL, lw=0.9, style="<|-|>", ms=5.0)
    text(ax, "c:noise label", xw, yw + 15.0, r"noise", color=TEAL_TX, ha="center")
    text(ax, "c:stable pulse label", xw, uy(-2.0 / 3.0) - 12.0, r"stable pulse", color=NAVY, ha="center")
    xb, yb = sx(-1.0), uy(2.0 / 3.0)
    dot(ax, "c:unstable pulse (dot)", xb, yb, WHITE, NAVY, d=5.0, mew=1.0, z=7)
    text(ax, "c:unstable pulse label", xb, yb + 13.0, r"unstable pulse", color=NAVY, ha="center")
    # escape path: along the curve, a little above it, from the well over the barrier and down the slow side
    sp = np.linspace(0.45, -1.7, 200)
    up = -sp + sp ** 3 / 3.0
    line(ax, "c:escape path (red dashed)", sx(sp), uy(up) + 7.0, RED, lw=1.0, ls=(0, (3.0, 2.0)), z=5)
    s_end = -1.95
    arrow(ax, "c:escape arrowhead", (sx(-1.7), uy(-(-1.7) + (-1.7) ** 3 / 3.0) + 7.0),
          (sx(s_end), uy(-s_end + s_end ** 3 / 3.0) + 7.0), RED, lw=1.0, ms=6.0)
    text(ax, "c:failure label", sx(-1.55) + 4.0, uy(-1.0) - 1.0, r"failure", color=RED_TX)
    frame(ax, "c", ox, oy, RW, RH)


def marker_hits(fig, pad_pt=1.0):
    """Text boxes against the extent of round markers (figcheck checks lines but not markers)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    k = fig.dpi / 72.0
    hits = []
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    for ln in fig.findobj(Line2D):
        if ln.axes is None or ln not in ln.axes.lines or ln.get_marker() in (None, "None", "", " "):
            continue
        r = 0.5 * (ln.get_markersize() + ln.get_markeredgewidth()) * k
        for px, py in ln.get_transform().transform(np.asarray(ln.get_xydata(), float)):
            for t in texts:
                bb = t.get_window_extent(rend)
                if (bb.x0 - pad_pt * k < px + r and px - r < bb.x1 + pad_pt * k
                        and bb.y0 - pad_pt * k < py + r and py - r < bb.y1 + pad_pt * k):
                    hits.append(t.get_text())
    print("marker check: %d hit(s)" % len(hits), hits)
    return len(hits)


def make_figure():
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.set_axis_off()
    top(ax, TOP_Y)
    cell(ax, 0.0, 0.0)
    escape(ax, RC_X, 0.0)
    text(ax, "a:title", 0.0, TOP_Y + PH + 4.5, r"\textbf{(a)} Calcium pulse along the cell", size=TT)
    text(ax, "b:title", 0.0, RH + 4.5, r"\textbf{(b)} Channels in one grid cell", size=TT)
    text(ax, "c:title", RC_X, RH + 4.5, r"\textbf{(c)} Failure near the fold", size=TT)
    return fig


if __name__ == "__main__":
    fig = make_figure()
    n_marker = marker_hits(fig)
    save(fig, os.environ.get("FIG1_NAME", "fig1_concept"))
    if n_marker:
        raise SystemExit("text touches a marker")
