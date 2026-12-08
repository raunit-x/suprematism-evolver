"""Arkhitektons as physical models: a multi-colour 3D-print export.

Two readings of the genome:

* ``massing`` (default): Malevich's plaster arkhitektons (Alpha, Zeta):
  the painting's blocks re-read as dense orthogonal masses with stepped
  accretions, settled under gravity (``src/shapes/massing.py``).
* ``faithful``: the painting's own planes extruded as they are, on a plinth
  in the ground colour, with posts under anything hovering.

Either way the result is watertight solids, one body per paint colour (or
a single white plaster body):

* Faithful blocks are extruded footprints (every 2D kind, concave ones included);
  ``sphere`` / ``cone`` / ``pyramid`` / ``tetra`` become true solids, as
  the painted renderer draws them.
* Where blocks of different colours interpenetrate, the one painted later
  keeps the volume, so the colour bodies never overlap.  Slicers then need
  no guessing about which filament fills a region.
* Thin features are thickened to ``min_feature_mm`` so everything prints.

Output is a zip holding a coloured ``.3mf`` (one object, one coloured
volume per filament), the same parts as
``.obj`` + ``.mtl``, one ``.stl`` per colour for any slicer, and a README
mapping parts to filament colours.
"""

from __future__ import annotations

import io
import math
import struct
import zipfile
from dataclasses import dataclass
from xml.sax.saxutils import escape

import numpy as np

from src.shapes.genome import Shape, ShapeGenome

ROUND_KINDS = ("circle", "ellipse", "cylinder")
APEX_KINDS = ("cone", "pyramid", "tetra")
_SEGMENTS = 96


@dataclass
class Part:
    name: str
    rgb: tuple[int, int, int]
    glass: bool
    verts: np.ndarray      # (n, 3) float, millimetres
    tris: np.ndarray       # (m, 3) int

    @property
    def hex(self) -> str:
        return "#%02X%02X%02X" % self.rgb

    def volume_cm3(self) -> float:
        a, b, c = (self.verts[self.tris[:, k]] for k in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0 / 1000.0)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _local_outline(shape: Shape, pw: float, ph: float) -> list[tuple[float, float]]:
    """Plan outline about the shape's centre, in mm, plan y downward."""
    from src.shapes.renderer import _get_shape_corners
    hw, hh = pw / 2.0, ph / 2.0
    if shape.kind in ROUND_KINDS or shape.kind in ("sphere", "cone"):
        if shape.kind in ("sphere", "cone"):
            hh = hw          # painted as round, w is the diameter
        return [(hw * math.cos(2 * math.pi * k / _SEGMENTS),
                 hh * math.sin(2 * math.pi * k / _SEGMENTS)) for k in range(_SEGMENTS)]
    if shape.kind == "pyramid":
        return [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    if shape.kind == "tetra":
        return [(0.0, -hh), (hw, hh), (-hw, hh)]
    # Pixel-unit minimums inside the corner helper (line thickness, arm
    # widths) are read as millimetres here, which keeps them printable.
    return _get_shape_corners(shape.kind, pw, ph)


def _outline_world(shape: Shape, k: float, min_mm: float) -> np.ndarray:
    """Plan outline in mm, y up (so the model reads like the painting seen
    from above), counter-clockwise."""
    pw = max(shape.w * k, min_mm)
    ph = max(shape.h * k, min_mm)
    a = math.radians(shape.rotation)
    ca, sa = math.cos(a), math.sin(a)
    pts = np.array([(shape.x * k + px * ca - py * sa, shape.y * k + px * sa + py * ca)
                    for px, py in _local_outline(shape, pw, ph)], np.float64)
    pts[:, 1] *= -1.0
    x, y = pts[:, 0], pts[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        pts = pts[::-1]
    return pts


def _solid(shape: Shape, k: float, z_scale: float, min_mm: float):
    """The block as a manifold, or None if it has no volume."""
    from manifold3d import CrossSection, Manifold
    if shape.depth <= 0 and shape.elevation <= 0:
        return None                      # a flat painted mark, not a block
    floor = max(0.0, shape.elevation - shape.depth) * k * z_scale
    height = max(max(shape.depth, 0.0) * k * z_scale, min_mm)
    pts = _outline_world(shape, k, min_mm)
    centre = np.array([shape.x * k, -shape.y * k])
    if shape.kind == "sphere":
        r = max(shape.w * k, min_mm) / 2.0
        ball = Manifold.sphere(1.0, _SEGMENTS).scale((r, r, height / 2.0))
        return ball.translate((centre[0], centre[1], floor + height / 2.0))
    cs = CrossSection([pts - centre])
    if cs.is_empty() or cs.area() < 1e-6:
        return None
    top = (0.0, 0.0) if shape.kind in APEX_KINDS else (1.0, 1.0)
    body = Manifold.extrude(cs, height, scale_top=top)
    return body.translate((centre[0], centre[1], floor))


def _inside(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = pt
    inside = False
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _post(shape: Shape, k: float, z_scale: float, min_mm: float, post_mm: float):
    """A square post from the ground up into the underside of ``shape``."""
    from manifold3d import Manifold
    floor = max(0.0, shape.elevation - shape.depth) * k * z_scale
    pts = _outline_world(shape, k, min_mm)
    c = pts.mean(0)
    # Under the middle of the block; for concave plans, the nearest point
    # toward a corner that is still under it.
    for p in [c] + [c + t * (v - c) for t in (0.5, 0.8) for v in pts]:
        if _inside(p, pts):
            break
    else:
        return None
    side = min(post_mm, 0.8 * max(min_mm, min(shape.w, shape.h) * k))
    # Stand on the plinth top (or the bed) and run a little way into the
    # block, so the two fuse.
    col = Manifold.cube((side, side, floor + 0.5), center=False)
    return col.translate((p[0] - side / 2, p[1] - side / 2, 0.0))


def _components(solids: list) -> list[set[int]]:
    """Connected groups, counting solids that merely touch (a roof under a
    floor, a block on the plinth) as joined: a slicer fuses those."""
    n = len(solids)
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    boxes = [np.array(m.bounding_box()) for m in solids]
    steps = ((0, 0, -.3), (0, 0, .3), (-.3, 0, 0), (.3, 0, 0), (0, -.3, 0), (0, .3, 0))
    for i in range(n):
        probes = None
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            if np.any(a[:3] > b[3:] + 0.3) or np.any(b[:3] > a[3:] + 0.3):
                continue
            if root(i) == root(j):
                continue
            if probes is None:
                probes = [solids[i].translate(d) for d in steps]
            if any(not (p ^ solids[j]).is_empty() for p in probes):
                parent[root(i)] = root(j)
    groups: dict[int, set[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), set()).add(i)
    return list(groups.values())


def _plan_extent(genome: ShapeGenome) -> float:
    """Largest horizontal span of the model in canvas units."""
    pts = [_outline_world(s, 1000.0, 0.0) / 1000.0 for s in genome.flatten()
           if s.depth > 0 or s.elevation > 0]
    if not pts:
        return 0.0
    allp = np.concatenate(pts)
    return float(max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1])))


PLASTER = (236, 234, 228)


def _faithful_solids(genome: ShapeGenome, size_mm: float, margin: float,
                     z_scale: float, min_mm: float):
    """The painting's own blocks, as painted: (shape, colour, glass, solid)."""
    extent = _plan_extent(genome)
    if extent <= 0:
        return [], 0.0
    k = (size_mm - 2 * margin) / extent
    out = []
    for s in genome.flatten():
        solid = _solid(s, k, z_scale, min_mm)
        if solid is not None and not solid.is_empty():
            out.append((s, s.color_idx, s.material == "glass", solid))
    return out, k


def _massing_solids(genome: ShapeGenome, size_mm: float, margin: float,
                    z_scale: float, min_mm: float):
    """Malevich's plaster-model reading of the genome (src/shapes/massing.py)."""
    from manifold3d import Manifold
    from src.shapes.massing import build_massing
    boxes = build_massing(genome)
    if not boxes:
        return [], 0.0
    xs = [v for b in boxes for v in (b.x0, b.x1)]
    ys = [v for b in boxes for v in (b.y0, b.y1)]
    # size_mm is the largest dimension, so towers fit the printer too.
    height = max(b.top for b in boxes) * z_scale
    k = (size_mm - 2 * margin) / max(max(xs) - min(xs), max(ys) - min(ys), height)
    out = []
    for b in boxes:
        dx, dy = max(b.dx * k, min_mm), max(b.dy * k, min_mm)
        dz = max(b.h * k * z_scale, min_mm)
        # Plan y runs down the canvas; flip so the model reads like the
        # painting seen from above.
        cube = Manifold.cube((dx, dy, dz)).translate(
            (b.cx * k - dx / 2, -b.cy * k - dy / 2, b.z0 * k * z_scale))
        out.append((None, b.color, b.glass, cube))
    return out, k


def build_parts(genome: ShapeGenome, palette: list[tuple],
                names: list[str] | None = None, size_mm: float = 160.0,
                form: str = "massing", mono: bool = False,
                z_scale: float = 1.0, plinth_mm: float | None = None,
                min_feature_mm: float = 1.2, post_mm: float = 2.4) -> tuple[list[Part], int]:
    """Watertight, non-overlapping colour bodies for one arkhitekton, and
    how many separate pieces the print falls into (1 = all connected).

    ``form``: "massing" (default) re-reads the genome as one of Malevich's
    plaster arkhitektons; "faithful" extrudes the painting's planes as they
    are, on a plinth, with posts under anything hovering.
    ``mono``: one white plaster body instead of the painted colours."""
    from manifold3d import CrossSection, Manifold, OpType

    if plinth_mm is None:
        plinth_mm = 3.0 if form == "faithful" else 0.0
    margin = max(4.0, 0.04 * size_mm) if plinth_mm > 0 else 0.0
    build = _faithful_solids if form == "faithful" else _massing_solids
    items, k = build(genome, size_mm, margin, z_scale, min_feature_mm)
    if not items:
        raise ValueError("This genome has no 3D blocks to print")

    def key_of(color: int, glass: bool) -> tuple[int, bool]:
        return (-1, False) if mono else (color % len(palette), glass)

    def rgb(idx: int) -> tuple[int, int, int]:
        if idx < 0:
            return PLASTER
        r, g, b = palette[idx % len(palette)]
        return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))

    def label(idx: int) -> str:
        if idx < 0:
            return "plaster"
        if names:
            return names[idx % len(names)]
        return "colour_%02d" % (idx % len(palette))

    # Later blocks win shared volume: walk back to front, keeping what is
    # not already claimed by something painted on top of it.
    claimed = Manifold()
    bodies: dict[tuple[int, bool], list] = {}
    solids = []
    for shape, color, glass, solid in reversed(items):
        solids.append((shape, solid))
        own = solid - claimed if not claimed.is_empty() else solid
        claimed = claimed + solid
        if own.is_empty() or own.volume() < 1e-3:
            continue
        bodies.setdefault(key_of(color, glass), []).append(own)

    # The ground: the plinth, or the print bed when there is none.
    lo, hi = np.array(claimed.bounding_box()[:3]), np.array(claimed.bounding_box()[3:])
    x0, y0, x1, y1 = lo[0] - margin, lo[1] - margin, hi[0] + margin, hi[1] + margin
    slab = CrossSection([np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])
    ground = Manifold.extrude(slab, max(plinth_mm, 1.0)).translate((0, 0, -max(plinth_mm, 1.0)))

    # Faithful form: clusters hovering on a level with nothing under them
    # stand on slim posts (as in architects' models), one under each of the
    # cluster's lowest blocks.  Posts only fill air, so they never cut into
    # a block.  (The massing form settles under gravity instead.)
    def floor_of(sh: Shape) -> float:
        return max(0.0, sh.elevation - sh.depth) * k * z_scale

    for _ in range(4 if post_mm > 0 and form == "faithful" else 0):
        groups = _components([m for _, m in solids] + [ground])
        floating = [g for g in groups if len(solids) not in g]
        if not floating:
            break
        for grp in floating:
            blocks = [solids[i][0] for i in grp]
            low = min(floor_of(b) for b in blocks)
            for b in blocks:
                if floor_of(b) > low + 0.1:
                    continue
                post = _post(b, k, z_scale, min_feature_mm, post_mm)
                if post is None:
                    continue
                post = post - claimed
                if post.is_empty() or post.volume() < 1e-3:
                    continue
                claimed = claimed + post
                solids.append((b, post))
                bodies.setdefault(key_of(b.color_idx, b.material == "glass"), []).append(post)

    parts: list[Part] = []
    if plinth_mm > 0:
        plinth = ground - claimed
        idx = -1 if mono else genome.bg_color_idx % len(palette)
        parts.append(_to_part(plinth, f"plinth_{label(idx)}", rgb(idx), False))

    for (idx, glass), pieces in sorted(bodies.items()):
        body = Manifold.batch_boolean(pieces, OpType.Add)
        name = label(idx) + ("_glass" if glass else "")
        parts.append(_to_part(body, name, rgb(idx), glass))

    # Underside on the bed, model in the positive octant.
    lo = np.min([p.verts.min(0) for p in parts], axis=0)
    for p in parts:
        p.verts = p.verts - lo
    pieces = _components([m for _, m in solids] + ([ground] if plinth_mm > 0 else []))
    return parts, len(pieces)


def _to_part(body, name: str, rgb: tuple[int, int, int], glass: bool) -> Part:
    mesh = body.to_mesh()
    verts = np.asarray(mesh.vert_properties, np.float64)[:, :3]
    tris = np.asarray(mesh.tri_verts, np.int64)
    return Part(name, rgb, glass, verts, tris)


# ---------------------------------------------------------------------------
# File formats
# ---------------------------------------------------------------------------

def _fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")


def write_3mf(parts: list[Part], title: str = "Arkhitekton") -> bytes:
    """Core-spec 3MF holding a single object: one mesh, each triangle
    coloured from a ``basematerials`` group (any 3MF reader), plus
    PrusaSlicer's volume map so it loads as one object with one part per
    colour, each on its own extruder."""
    mats = "".join(
        f'<base name="{escape(p.name)}" displaycolor="{p.hex}{"99" if p.glass else "FF"}"/>'
        for p in parts)
    verts, tris, ranges = [], [], []
    base = first = 0
    for i, p in enumerate(parts):
        verts.append("".join(f'<vertex x="{_fmt(x)}" y="{_fmt(y)}" z="{_fmt(z)}"/>'
                             for x, y, z in p.verts))
        tris.append("".join(f'<triangle v1="{a + base}" v2="{b + base}" v3="{c + base}" pid="2" p1="{i}"/>'
                            for a, b, c in p.tris))
        ranges.append((first, first + len(p.tris) - 1))
        base += len(p.verts)
        first += len(p.tris)
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f'<metadata name="Title">{escape(title)}</metadata>'
        '<metadata name="Application">Suprematism Breeder</metadata>'
        f'<resources><basematerials id="2">{mats}</basematerials>'
        f'<object id="1" name="{escape(title)}" type="model" pid="2" pindex="0">'
        f'<mesh><vertices>{"".join(verts)}</vertices><triangles>{"".join(tris)}</triangles></mesh>'
        '</object></resources><build><item objectid="1"/></build></model>')
    vols = "".join(
        f'<volume firstid="{a}" lastid="{b}">'
        f'<metadata type="volume" key="name" value="{escape(p.name)}"/>'
        '<metadata type="volume" key="volume_type" value="ModelPart"/>'
        f'<metadata type="volume" key="extruder" value="{i + 1}"/>'
        '</volume>' for i, (p, (a, b)) in enumerate(zip(parts, ranges)))
    config = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<config>'
        f'<object id="1" instances_count="1">'
        f'<metadata type="object" key="name" value="{escape(title)}"/>{vols}'
        '</object></config>')
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '<Default Extension="config" ContentType="text/xml"/>'
        '</Types>')
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        '</Relationships>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model)
        zf.writestr("Metadata/Slic3r_PE_model.config", config)
    return buf.getvalue()


def write_obj(parts: list[Part], mtl_name: str) -> tuple[str, str]:
    mtl, obj = [], [f"mtllib {mtl_name}"]
    base = 1
    for p in parts:
        r, g, b = (c / 255.0 for c in p.rgb)
        mtl += [f"newmtl {p.name}", f"Kd {r:.4f} {g:.4f} {b:.4f}",
                f"d {0.6 if p.glass else 1.0}", ""]
        obj += [f"o {p.name}", f"usemtl {p.name}"]
        obj += [f"v {_fmt(x)} {_fmt(y)} {_fmt(z)}" for x, y, z in p.verts]
        obj += [f"f {a + base} {b + base} {c + base}" for a, b, c in p.tris]
        base += len(p.verts)
    return "\n".join(obj) + "\n", "\n".join(mtl)


def write_stl(part: Part) -> bytes:
    a, b, c = (part.verts[part.tris[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(part.tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"] = n
    rec["v"] = np.stack([a, b, c], 1)
    header = part.name.encode("ascii", "replace")[:80].ljust(80, b" ")
    return header + struct.pack("<I", len(rec)) + rec.tobytes()


def export_print_zip(genome: ShapeGenome, palette: list[tuple],
                     names: list[str] | None = None, stem: str = "arkhitekton",
                     size_mm: float = 160.0, **kw) -> bytes:
    """Everything needed to print one arkhitekton, as a zip."""
    parts, pieces = build_parts(genome, palette, names, size_mm=size_mm, **kw)
    obj, mtl = write_obj(parts, f"{stem}.mtl")
    dims = np.max([p.verts.max(0) for p in parts], axis=0)
    lines = [
        f"{stem}: 3D print of an Arkhitekton",
        "",
        f"Size: {dims[0]:.0f} x {dims[1]:.0f} x {dims[2]:.1f} mm (W x D x H), units in mm.",
        "",
        f"{stem}.3mf   one object, one part per colour, each on its own extruder",
        f"{stem}.obj   same parts with an .mtl of colours",
        "stl/         one STL per colour, all in the same coordinates: load",
        "             them together as parts of one object and assign filaments",
        "",
        "Parts never overlap: where blocks interpenetrate, the one painted on",
        "top keeps the volume.",
        "",
        "Printing: turn supports on (cantilevered plates and overhanging",
        "tiers); the masses are solid, so 10-15% infill is plenty.  Colours",
        "change many times per layer: use a wipe tower placed clear of the",
        "model.  Size is set so the largest dimension is 160 mm; scale in",
        "the slicer if your printer is smaller.",
        ("All blocks are connected into one piece." if pieces <= 1 else
         f"The print is {pieces} separate pieces: {pieces - 1} block(s) float clear "
         "of the rest and need supports, or glue them on after printing."),
        "",
        "Part                          Colour    Volume",
    ]
    lines += [f"{p.name:<30}{p.hex}   {p.volume_cm3():6.2f} cm3"
              + ("  (glass: translucent filament)" if p.glass else "") for p in parts]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{stem}.3mf", write_3mf(parts, stem))
        zf.writestr(f"{stem}.obj", obj)
        zf.writestr(f"{stem}.mtl", mtl)
        for i, p in enumerate(parts):
            zf.writestr(f"stl/{i:02d}_{p.name}.stl", write_stl(p))
        zf.writestr("README.txt", "\n".join(lines) + "\n")
    return buf.getvalue()
