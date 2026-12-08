"""Arkhitektons as physical models: a multi-colour 3D-print export.

The expressed genome already is a 3D model (plan footprint, ``elevation`` =
roof height, ``depth`` = height of the block); this turns it into
watertight solids, one body per paint colour, sitting on a plinth in the
painting's ground colour.

* Blocks are extruded footprints (every 2D kind, concave ones included);
  ``sphere`` / ``cone`` / ``pyramid`` / ``tetra`` become true solids, as
  the painted renderer draws them.
* Where blocks of different colours interpenetrate, the one painted later
  keeps the volume, so the colour bodies never overlap.  Slicers then need
  no guessing about which filament fills a region.
* Thin features are thickened to ``min_feature_mm`` so everything prints.

Output is a zip holding a coloured ``.3mf`` (one part per colour, all in
one object: Bambu Studio, OrcaSlicer, PrusaSlicer), the same parts as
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


def build_parts(genome: ShapeGenome, palette: list[tuple],
                names: list[str] | None = None, size_mm: float = 160.0,
                z_scale: float = 1.0, plinth_mm: float = 3.0,
                min_feature_mm: float = 1.2, post_mm: float = 2.4) -> tuple[list[Part], int]:
    """Watertight, non-overlapping colour bodies for one arkhitekton, and
    how many separate pieces the print falls into (1 = all connected)."""
    from manifold3d import CrossSection, Manifold, OpType

    extent = _plan_extent(genome)
    if extent <= 0:
        raise ValueError("This genome has no 3D blocks to print")
    margin = max(4.0, 0.04 * size_mm) if plinth_mm > 0 else 0.0
    k = (size_mm - 2 * margin) / extent     # size_mm spans the whole print

    def rgb(idx: int) -> tuple[int, int, int]:
        r, g, b = palette[idx % len(palette)]
        return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))

    def label(idx: int) -> str:
        if names:
            return names[idx % len(names)]
        return "colour_%02d" % (idx % len(palette))

    # Later blocks win shared volume: walk back to front, keeping what is
    # not already claimed by something painted on top of it.
    claimed = Manifold()
    bodies: dict[tuple[int, bool], list] = {}
    outlines = []
    solids = []
    for s in reversed(genome.flatten()):
        solid = _solid(s, k, z_scale, min_feature_mm)
        if solid is None or solid.is_empty():
            continue
        outlines.append(_outline_world(s, k, min_feature_mm))
        solids.append((s, solid))
        own = solid - claimed if not claimed.is_empty() else solid
        claimed = claimed + solid
        if own.is_empty() or own.volume() < 1e-3:
            continue
        key = (s.color_idx % len(palette), s.material == "glass")
        bodies.setdefault(key, []).append(own)

    # The ground: the plinth, or the print bed when there is none.
    allp = np.concatenate(outlines)
    (x0, y0), (x1, y1) = allp.min(0) - margin, allp.max(0) + margin
    slab = CrossSection([np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])
    ground = Manifold.extrude(slab, max(plinth_mm, 1.0)).translate((0, 0, -max(plinth_mm, 1.0)))

    # Clusters hovering on a level with nothing under them stand on slim
    # posts (as in architects' models), one under each of the cluster's
    # lowest blocks, down to the ground.  Posts only fill air, so they never
    # cut into a block; where one meets a lower block it simply stops there.
    def floor_of(sh: Shape) -> float:
        return max(0.0, sh.elevation - sh.depth) * k * z_scale

    for _ in range(4 if post_mm > 0 else 0):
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
                key = (b.color_idx % len(palette), b.material == "glass")
                bodies.setdefault(key, []).append(post)

    parts: list[Part] = []
    if plinth_mm > 0:
        plinth = ground - claimed
        idx = genome.bg_color_idx % len(palette)
        parts.append(_to_part(plinth, f"plinth_{label(idx)}", rgb(idx), False))

    for (idx, glass), pieces in sorted(bodies.items()):
        body = Manifold.batch_boolean(pieces, OpType.Add)
        name = label(idx) + ("_glass" if glass else "")
        parts.append(_to_part(body, name, rgb(idx), glass))

    # Plinth underside on the bed, model in the positive octant.
    lo = np.min([p.verts.min(0) for p in parts], axis=0)
    for p in parts:
        p.verts = p.verts - lo
    return parts, len(_components([m for _, m in solids] + [ground]))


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
    """Core-spec 3MF: a basematerials colour per part, the parts as
    components of one object so slicers load them as one multi-part model."""
    mats = "".join(
        f'<base name="{escape(p.name)}" displaycolor="{p.hex}{"99" if p.glass else "FF"}"/>'
        for p in parts)
    objs = []
    for i, p in enumerate(parts):
        v = "".join(f'<vertex x="{_fmt(x)}" y="{_fmt(y)}" z="{_fmt(z)}"/>' for x, y, z in p.verts)
        t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in p.tris)
        objs.append(f'<object id="{i + 2}" name="{escape(p.name)}" type="model" pid="1" pindex="{i}">'
                    f"<mesh><vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>")
    comps = "".join(f'<component objectid="{i + 2}"/>' for i in range(len(parts)))
    parent = len(parts) + 2
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f'<metadata name="Title">{escape(title)}</metadata>'
        '<metadata name="Application">Suprematism Breeder</metadata>'
        f'<resources><basematerials id="1">{mats}</basematerials>{"".join(objs)}'
        f'<object id="{parent}" name="{escape(title)}" type="model"><components>{comps}</components></object>'
        f'</resources><build><item objectid="{parent}"/></build></model>')
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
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
        f"{stem}: multi-colour 3D print of an Arkhitekton",
        "",
        f"Size: {dims[0]:.0f} x {dims[1]:.0f} x {dims[2]:.1f} mm (W x D x H), units in mm.",
        "",
        f"{stem}.3mf   one object, one part per colour (Bambu Studio, OrcaSlicer, PrusaSlicer)",
        f"{stem}.obj   same parts with an .mtl of colours",
        "stl/         one STL per colour, all in the same coordinates: load",
        "             them together as parts of one object and assign filaments",
        "",
        "Parts never overlap: where blocks interpenetrate, the one painted on",
        "top keeps the volume.  Overhangs and floating blocks need supports.",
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
