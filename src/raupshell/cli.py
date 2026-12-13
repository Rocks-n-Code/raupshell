"""Command line: ``raupshell -W 2 -D 0.3 -T 0 -o shell.stl``."""

import argparse
import sys

from .mesh import build_mesh, whorls_overlap
from .model import ShellParams
from .presets import PRESETS, get_preset
from .stl import write_stl


def main(argv=None):
    p = argparse.ArgumentParser(prog="raupshell", description="Make an STL of a shell from Raup's (1966) coiling model.")
    p.add_argument("--preset", choices=sorted(PRESETS), help="start from a named form; -W/-D/-T/-S override it")
    p.add_argument("-W", type=float, help="whorl expansion rate (>1)")
    p.add_argument("-D", type=float, help="distance from coiling axis, 0 to <1")
    p.add_argument("-T", type=float, help="translation rate along the axis")
    p.add_argument("-S", type=float, help="aperture shape, height/width")
    p.add_argument("--whorls", type=float, help="revolutions to draw (default: automatic)")
    p.add_argument("--sinistral", action="store_true", help="left-handed coiling")
    p.add_argument("--thickness", type=float, help="wall thickness as a fraction of the aperture half-width; 0 = solid")
    p.add_argument("--size", type=float, default=60.0, help="longest dimension in mm (default 60)")
    p.add_argument("--steps", type=int, default=96, help="samples per whorl (default 96)")
    p.add_argument("--segments", type=int, default=48, help="samples around the aperture (default 48)")
    p.add_argument("--ascii", action="store_true", help="write ASCII STL instead of binary")
    p.add_argument("-o", "--output", default="shell.stl")
    args = p.parse_args(argv)

    params = get_preset(args.preset) if args.preset else ShellParams()
    changes = {k: v for k, v in {
        "W": args.W, "D": args.D, "T": args.T, "S": args.S,
        "whorls": args.whorls, "thickness": args.thickness,
    }.items() if v is not None}
    if args.sinistral:
        changes["dextral"] = False
    try:
        params = params.with_(**changes)
    except ValueError as e:
        p.error(str(e))

    mesh = build_mesh(params, steps_per_whorl=args.steps, segments=args.segments).scaled(args.size)
    write_stl(mesh, args.output, binary=not args.ascii)
    print(f"wrote {args.output}: {len(mesh.faces)} triangles, W={params.W} D={params.D} T={params.T} S={params.S}")
    if whorls_overlap(params):
        print("note: whorls overlap; each new whorl is trimmed where it meets the shell already there")
    return 0


if __name__ == "__main__":
    sys.exit(main())
