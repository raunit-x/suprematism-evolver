"""An Arkhitekton genome read as one of Malevich's plaster arkhitektons.

The paintings scatter thin planes over a ground; Malevich's models (Alpha,
Beta, Gota, Zeta, 1920-27) are dense masses of orthogonal blocks: a few
big volumes, and on every top and flank smaller blocks, and on those
smaller still, stepping down in scale, all standing on one another.

``build_massing`` keeps what the genome decides (which blocks, their
proportions, colours, which sit on which, the dominant axis) and re-reads it
in that language:

1. Every element is snapped to the composition's dominant axis and becomes
   a rectangular block; pyramids and cones become stepped ziggurats.
2. Plates are thickened into volumes (towers keep their height).
3. Scattered elements are pulled in until they interlock with the cluster.
4. Each block grows accretions: stepped blocks on its roof, lower blocks
   and stairs on its flanks, small cubes along its edges.  A seeded RNG
   derived from the genome keeps the model the same for the same painting.
5. Everything settles under gravity: a block rests on whatever is under its
   centre; a mass with nothing under it is built up from what lies below
   rather than floating.

Coordinates are canvas units in the axis frame (x along the dominant
axis); ``print3d`` scales to millimetres.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

from src.shapes.genome import ShapeGenome

MAX_BOXES = 220


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    h: float
    color: int
    glass: bool = False
    floor: float = 0.0       # intended floor, orders the gravity pass
    z0: float = 0.0          # settled floor
    role: str = "mass"       # mass, plate, top, side, step, nub
    parent: int = -1
    fill: bool = False       # build up from below instead of dropping

    @property
    def dx(self) -> float:
        return self.x1 - self.x0

    @property
    def dy(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def top(self) -> float:
        return self.z0 + self.h


def _seed(genome: ShapeGenome) -> int:
    sig = ";".join(f"{s.kind}{s.x:.4f}{s.y:.4f}{s.w:.4f}{s.h:.4f}{s.rotation:.2f}{s.color_idx}"
                   for s in genome.flatten())
    return zlib.crc32(sig.encode())


def _axis(shapes) -> float:
    """Dominant direction (degrees), area-weighted, modulo 90."""
    c = sum(s.w * s.h * math.cos(math.radians(4 * s.rotation)) for s in shapes)
    s_ = sum(s.w * s.h * math.sin(math.radians(4 * s.rotation)) for s in shapes)
    return math.degrees(math.atan2(s_, c)) / 4


# ---------------------------------------------------------------------------
# Elements in the axis frame
# ---------------------------------------------------------------------------

@dataclass
class _El:
    x: float
    y: float
    w: float
    d: float
    depth: float
    floor: float
    color: int
    glass: bool
    kind: str

    @property
    def area(self) -> float:
        return self.w * self.d


def _elements(genome: ShapeGenome) -> list[_El]:
    shapes = [s for s in genome.flatten() if s.depth > 0 or s.elevation > 0]
    if not shapes:
        return []
    axis = _axis(shapes)
    ca, sa = math.cos(math.radians(-axis)), math.sin(math.radians(-axis))
    out = []
    for s in shapes:
        w, d = s.w, s.h
        if s.kind in ("sphere", "cylinder", "cone", "circle"):
            d = w
        elif s.kind == "line":
            d = max(min(w, d) / 8, 0.004)
        if round((s.rotation - axis) / 90.0) % 2:
            w, d = d, w
        out.append(_El(s.x * ca - s.y * sa, s.x * sa + s.y * ca, w, d, max(s.depth, 0.0),
                       max(0.0, s.elevation - s.depth), s.color_idx,
                       s.material == "glass", s.kind))
    return sorted(out, key=lambda e: -e.area)


def _box_at(x: float, y: float, w: float, d: float, h: float, e: _El, floor: float,
            role: str, parent: int) -> Box:
    return Box(x - w / 2, y - d / 2, x + w / 2, y + d / 2, h, e.color, e.glass, floor,
               role=role, parent=parent)


def _host(boxes: list[Box], x: float, y: float, roles=("mass", "tier")) -> int:
    """The highest mass whose roof is over (x, y), else the nearest mass."""
    over = [i for i, b in enumerate(boxes) if b.role in roles
            and b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1]
    if over:
        return max(over, key=lambda i: boxes[i].floor + boxes[i].h)
    cand = [i for i, b in enumerate(boxes) if b.role in roles]
    return min(cand, key=lambda i: math.hypot(max(boxes[i].x0 - x, 0, x - boxes[i].x1),
                                              max(boxes[i].y0 - y, 0, y - boxes[i].y1)))


def _flush(lo: float, hi: float, c: float, size: float) -> tuple[float, float]:
    """Place an interval of ``size`` near ``c`` inside [lo, hi], snapping to
    an end when it comes close (blocks line up with their host's faces)."""
    size = min(size, hi - lo)
    a = min(max(c - size / 2, lo), hi - size)
    if a - lo < 0.22 * (hi - lo):
        a = lo
    elif hi - (a + size) < 0.22 * (hi - lo):
        a = hi - size
    return a, a + size


# ---------------------------------------------------------------------------
# The hierarchy: main body, secondary masses, details, plates
# ---------------------------------------------------------------------------

def _is_vertical(els: list[_El], rng: np.random.Generator) -> bool:
    """Zeta/Gota (towers) or Alpha/Beta (a long horizontal body)?  Towers
    in the genome, and a compact main element, make a vertical model."""
    big = els[: max(3, len(els) // 3)]
    towers = sum(1 for e in big if e.depth > 0.8 * min(e.w, e.d))
    lead = els[0]
    compact = max(lead.w, lead.d) / max(min(lead.w, lead.d), 1e-6) < 2.2
    score = 0.35 * towers + (0.4 if compact else 0.0) + 0.25 * rng.random()
    return score > 0.62


def _hierarchy(els: list[_El], vertical: bool, rng: np.random.Generator) -> list[Box]:
    lead = els[0]
    L, D = max(lead.w, lead.d), min(lead.w, lead.d)
    along_x = lead.w >= lead.d
    if vertical:
        D = max(D, 0.6 * L)                       # a tower stands on a broad base
        H0 = L * rng.uniform(0.6, 0.9)
    else:
        D = max(D, L * rng.uniform(0.2, 0.32))    # a long bar, never a blade
        H0 = D * rng.uniform(0.55, 0.95)
    w, d = (L, D) if along_x else (D, L)
    boxes = [_box_at(lead.x, lead.y, w, d, H0, lead, 0.0, "mass", -1)]
    main = boxes[0]
    min_size = 0.014 * L

    rest = els[1:]
    masses = [e for e in rest if e.area >= 0.06 * lead.area][:5]
    bars = [e for e in rest if e not in masses
            and max(e.w, e.d) > 5 * min(e.w, e.d) and max(e.w, e.d) > 0.25 * L][:2]
    details = [e for e in rest if e not in masses and e not in bars][:9]

    for e in masses:
        ew = min(e.w, 0.8 * main.dx)
        ed = min(e.d, 0.8 * main.dy)
        inside = main.x0 < e.x < main.x1 and main.y0 < e.y < main.y1
        if inside and (e.floor > 0.01 or rng.random() < 0.45):
            # A tier: stands on the mass beneath it, set back from its edges.
            h = _host(boxes, e.x, e.y)
            p = boxes[h]
            ew, ed = min(ew, 0.85 * p.dx), min(ed, 0.85 * p.dy)
            x0, x1 = _flush(p.x0, p.x1, e.x, ew)
            y0, y1 = _flush(p.y0, p.y1, e.y, ed)
            th = (p.h * rng.uniform(0.35, 0.6) if vertical
                  else min(ew, ed) * rng.uniform(0.35, 0.7))
            boxes.append(Box(x0, y0, x1, y1, th, e.color, e.glass, p.floor + p.h,
                             role="tier", parent=h))
        else:
            # A wing: a lower mass pushed into the body from the side.
            hh = (H0 * rng.uniform(0.3, 0.7) if vertical
                  else H0 * rng.uniform(0.35, 0.85))
            boxes.append(_box_at(e.x, e.y, ew, ed, hh, e, 0.0, "mass", -1))
    _compact(boxes)

    for e in details:
        h = _host(boxes, e.x, e.y)
        p = boxes[h]
        # Chunky cuboids, not slivers: at most 3:1, never thinner than a
        # tenth of the host.
        floor_ = max(min_size, 0.1 * min(p.dx, p.dy))
        ew = min(max(e.w, floor_), 0.5 * p.dx)
        ed = min(max(e.d, floor_), 0.5 * p.dy)
        ew, ed = min(ew, 3 * ed), min(ed, 3 * ew)
        x0, x1 = _flush(p.x0, p.x1, e.x, ew)
        y0, y1 = _flush(p.y0, p.y1, e.y, ed)
        th = max(min(ew, ed) * rng.uniform(0.45, 1.1), min_size)
        if vertical:
            th = max(th, p.h * rng.uniform(0.2, 0.45))
        boxes.append(Box(x0, y0, x1, y1, th, e.color, e.glass, p.floor + p.h,
                         role="tier", parent=h))

    for e in bars:
        # Thin bars become plates laid on a roof and cantilevered past its
        # edge, as on Alpha.
        h = _host(boxes, e.x, e.y)
        p = boxes[h]
        long_x = e.w >= e.d
        length = min(max(e.w, e.d), 0.6 * L)
        width = max(min(e.w, e.d) * 2.5, 2 * min_size)
        over = length * rng.uniform(0.25, 0.45)
        t = max(min_size * 0.9, 0.012 * L)
        if long_x:
            y0, y1 = _flush(p.y0, p.y1, e.y, min(width, 0.6 * p.dy))
            x0 = p.x1 + over - length if e.x > p.cx else p.x0 - over
            box = (x0, y0, x0 + length, y1)
        else:
            x0, x1 = _flush(p.x0, p.x1, e.x, min(width, 0.6 * p.dx))
            y0 = p.y1 + over - length if e.y > p.cy else p.y0 - over
            box = (x0, y0, x1, y0 + length)
        boxes.append(Box(*box, t, e.color, e.glass, p.floor + p.h, role="plate", parent=h))
    return boxes


def _compact(boxes: list[Box]) -> None:
    """Pull free-standing masses in until they interlock with the body."""
    roots = [i for i, b in enumerate(boxes) if b.parent < 0]
    main = roots[0]
    placed = [main]
    m = boxes[main]
    for i in sorted(roots[1:], key=lambda i: math.hypot(boxes[i].cx - m.cx, boxes[i].cy - m.cy)):
        b = boxes[i]
        p = boxes[min(placed, key=lambda j: _gap(b, boxes[j]))]
        dx = dy = 0.0
        emb = 0.3
        if b.x0 >= p.x1 - emb * min(b.dx, p.dx):
            dx = p.x1 - b.x0 - emb * min(b.dx, p.dx)
        elif b.x1 <= p.x0 + emb * min(b.dx, p.dx):
            dx = p.x0 - b.x1 + emb * min(b.dx, p.dx)
        if b.y0 >= p.y1 - emb * min(b.dy, p.dy):
            dy = p.y1 - b.y0 - emb * min(b.dy, p.dy)
        elif b.y1 <= p.y0 + emb * min(b.dy, p.dy):
            dy = p.y0 - b.y1 + emb * min(b.dy, p.dy)
        # Keep only the shorter move when both apply: it should sit against
        # a face, not hang off a corner.
        if dx and dy:
            if abs(dx) < abs(dy) and _overlap(b.y0, b.y1, p.y0, p.y1):
                dy = 0.0
            elif _overlap(b.x0, b.x1, p.x0, p.x1):
                dx = 0.0
        _shift_family(boxes, i, dx, dy)
        placed.append(i)


def _gap(a: Box, b: Box) -> float:
    gx = max(b.x0 - a.x1, a.x0 - b.x1, 0.0)
    gy = max(b.y0 - a.y1, a.y0 - b.y1, 0.0)
    return math.hypot(gx, gy)


def _overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return a0 < b1 and b0 < a1


def _shift_family(boxes: list[Box], root: int, dx: float, dy: float) -> None:
    fam = {root}
    for j, b in enumerate(boxes):
        if b.parent in fam:
            fam.add(j)
    for j in fam:
        b = boxes[j]
        b.x0 += dx
        b.x1 += dx
        b.y0 += dy
        b.y1 += dy


# ---------------------------------------------------------------------------
# Accretion
# ---------------------------------------------------------------------------

def _span(lo: float, hi: float, length: float, rng: np.random.Generator) -> tuple[float, float]:
    """Place a sub-interval of ``length`` in [lo, hi]: mostly flush with an
    end (the models' blocks line up with their host's faces), else free."""
    length = min(length, hi - lo)
    r = rng.random()
    if r < 0.4:
        return lo, lo + length
    if r < 0.8:
        return hi - length, hi
    a = rng.uniform(lo, hi - length)
    return a, a + length


def _grow(boxes: list[Box], i: int, level: int, min_size: float, vertical: bool,
          rng: np.random.Generator) -> None:
    b = boxes[i]
    m = min(b.dx, b.dy)
    if level > 2 or m < 2.5 * min_size or len(boxes) >= MAX_BOXES:
        return
    new: list[int] = []
    # Roof: a smaller block stepping up, flush to an edge or a corner;
    # on towers, tall setbacks.
    for _ in range(int(rng.integers(1 if level == 0 else 0, 3))):
        lo, hi = (0.45, 0.8) if vertical else (0.3, 0.65)
        w = max(b.dx * rng.uniform(lo, hi), min_size)
        d = max(b.dy * rng.uniform(lo, hi), min_size)
        x0, x1 = _span(b.x0, b.x1, w, rng)
        y0, y1 = _span(b.y0, b.y1, d, rng)
        h = (b.h * rng.uniform(0.25, 0.5) if vertical
             else min(w, d) * rng.uniform(0.3, 0.75))
        boxes.append(Box(x0, y0, x1, y1, max(h, min_size), b.color, b.glass,
                         b.floor + b.h, role="top", parent=i))
        new.append(len(boxes) - 1)

    # Low wings at the base of the big masses.
    if b.role == "mass" and level == 0:
        for _ in range(int(rng.integers(0, 3))):
            face = int(rng.integers(4))
            along = (b.x0, b.x1) if face < 2 else (b.y0, b.y1)
            across = b.dy if face < 2 else b.dx
            a0, a1 = _span(along[0], along[1],
                           max((along[1] - along[0]) * rng.uniform(0.15, 0.4), min_size), rng)
            out = max(across * rng.uniform(0.15, 0.35), min_size)
            emb = 0.3 * out
            h = b.h * rng.uniform(0.2, 0.5)
            box = {0: (a0, b.y0 - out, a1, b.y0 + emb), 1: (a0, b.y1 - emb, a1, b.y1 + out),
                   2: (b.x0 - out, a0, b.x0 + emb, a1), 3: (b.x1 - emb, a0, b.x1 + out, a1)}[face]
            boxes.append(Box(*box, max(h, min_size), b.color, b.glass, b.floor,
                             role="side", parent=i))
            new.append(len(boxes) - 1)

        # Now and then a flight of steps down one flank (Zeta).
        if rng.random() < (0.35 if vertical else 0.15):
            face = int(rng.integers(4))
            n = int(rng.integers(3, 7))
            along = (b.x0, b.x1) if face < 2 else (b.y0, b.y1)
            a0, a1 = _span(along[0], along[1], (along[1] - along[0]) * rng.uniform(0.3, 0.7), rng)
            tread = max(min_size, m * rng.uniform(0.04, 0.07))
            rise = min(b.h * 0.5, tread * n * 1.2) / n
            for k in range(n):
                out = tread * (n - k)
                box = {0: (a0, b.y0 - out, a1, b.y0 + tread), 1: (a0, b.y1 - tread, a1, b.y1 + out),
                       2: (b.x0 - out, a0, b.x0 + tread, a1), 3: (b.x1 - tread, a0, b.x1 + out, a1)}[face]
                boxes.append(Box(*box, rise * (k + 1), b.color, b.glass, b.floor,
                                 role="step", parent=i))

    # Small cubes along the roof edges (Alpha's crenellation).
    if rng.random() < 0.5 and m > 6 * min_size:
        s0 = max(min_size, m * rng.uniform(0.06, 0.12))
        for _ in range(int(rng.integers(1, 4))):
            x0, x1 = _span(b.x0, b.x1, s0 * rng.uniform(1, 2.2), rng)
            y0, y1 = _span(b.y0, b.y1, s0, rng)
            boxes.append(Box(x0, y0, x1, y1, s0 * rng.uniform(0.6, 1.2), b.color,
                             b.glass, b.floor + b.h, role="nub", parent=i))

    for j in new:
        _grow(boxes, j, level + 1, min_size, vertical, rng)


# ---------------------------------------------------------------------------
# 5. Gravity
# ---------------------------------------------------------------------------

def _settle(boxes: list[Box]) -> None:
    """Gravity: each block rests on the highest roof under its centre."""
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i].floor, i))
    placed: list[int] = []
    for i in order:
        b = boxes[i]
        z = 0.0
        for j in placed:
            p = boxes[j]
            if p.x0 < b.cx < p.x1 and p.y0 < b.cy < p.y1:
                z = max(z, p.top)
        if b.role == "plate" and b.parent >= 0:
            z = boxes[b.parent].top                # cantilevered off its roof
        b.z0 = z
        placed.append(i)


def _touch(a: Box, b: Box, eps: float) -> bool:
    """Joined by a face (or interpenetrating), not just along an edge or at
    a corner: those print as fragile joints."""
    gaps = (max(b.x0 - a.x1, a.x0 - b.x1), max(b.y0 - a.y1, a.y0 - b.y1),
            max(b.z0 - a.top, a.z0 - b.top))
    if any(g > eps for g in gaps):
        return False
    # Gap ~0 is contact; below -min_overlap is real overlap in that axis.
    overlap = [g < -0.02 * max(min(a.dx, a.dy, b.dx, b.dy), eps) for g in gaps]
    return sum(overlap) >= 2


def _attach_loose(boxes: list[Box], eps: float) -> None:
    """Anything still apart from the main body (a plate that dropped to the
    ground beside it) is slid against the nearest block of the body."""
    for _ in range(len(boxes)):
        n = len(boxes)
        comp = [-1] * n
        c = 0
        for s in range(n):
            if comp[s] >= 0:
                continue
            stack = [s]
            comp[s] = c
            while stack:
                i = stack.pop()
                for j in range(n):
                    if comp[j] < 0 and _touch(boxes[i], boxes[j], eps):
                        comp[j] = c
                        stack.append(j)
            c += 1
        if c <= 1:
            return
        vol = [0.0] * c
        for i, b in enumerate(boxes):
            vol[comp[i]] += b.dx * b.dy * b.h
        main = int(np.argmax(vol))
        body = [i for i in range(n) if comp[i] == main]
        loose = [i for i in range(n) if comp[i] != main]
        # Move the loose group whose nearest member is closest.
        best = min(((i, j) for i in loose for j in body),
                   key=lambda ij: _gap(boxes[ij[0]], boxes[ij[1]]))
        i, j = best
        grp = [k for k in range(n) if comp[k] == comp[i]]
        a, p = boxes[i], boxes[j]

        def embed(a0, a1, p0, p1):
            """Shift making [a0, a1] overlap [p0, p1] by a fifth of the
            smaller span, toward p."""
            need = 0.2 * min(a1 - a0, p1 - p0)
            have = min(a1, p1) - max(a0, p0)
            if have >= need:
                return 0.0
            return (need - have) * (1 if (p0 + p1) > (a0 + a1) else -1)

        dx = embed(a.x0, a.x1, p.x0, p.x1)
        dy = embed(a.y0, a.y1, p.y0, p.y1)
        # Then in height: on its roof if above it, against its floor if
        # below, left alone if they already share some height.
        if a.z0 >= p.top:
            dz = p.top - a.z0
        elif a.top <= p.z0:
            dz = p.z0 - a.top
        else:
            dz = 0.0
        for k in grp:
            b = boxes[k]
            b.x0 += dx
            b.x1 += dx
            b.y0 += dy
            b.y1 += dy
            b.z0 = max(0.0, b.z0 + dz)


def build_massing(genome: ShapeGenome) -> list[Box]:
    """The genome as a list of settled, axis-aligned blocks (canvas units),
    in painting order: later blocks win shared volume."""
    rng = np.random.default_rng(_seed(genome))
    els = _elements(genome)
    if not els:
        return []
    vertical = _is_vertical(els, rng)
    boxes = _hierarchy(els, vertical, rng)
    L = max(boxes[0].dx, boxes[0].dy)
    min_size = 0.014 * L
    for i in range(len(boxes)):
        if boxes[i].role in ("mass", "tier"):
            _grow(boxes, i, 0 if boxes[i].role == "mass" else 1, min_size, vertical, rng)
    _settle(boxes)
    _attach_loose(boxes, 1e-6 * L)
    # Keep the proportions of the models: Alpha is low and long, Zeta about
    # one and a half times as tall as it is wide.
    plan = max(max(b.x1 for b in boxes) - min(b.x0 for b in boxes),
               max(b.y1 for b in boxes) - min(b.y0 for b in boxes))
    height = max(b.top for b in boxes)
    cap = (1.5 if vertical else 0.55) * plan
    if height > cap:
        f = cap / height
        for b in boxes:
            b.z0 *= f
            b.h *= f
    return boxes
