"""Reproduce the results of one milestone.

    python -m pipelines milestone1                 # Müller–Brown MD, score model, metrics, figures + ala2 overview
    python -m pipelines milestone2                 # geometry check, ala2 denoiser, geodesics, transition paths, figures
    python -m pipelines milestone2 --force         # recompute finished steps instead of reusing them
    python -m pipelines milestone2 --stage ala2    # run a single Milestone 2 stage (geometry|ala2|geodesics|figures)
"""
import argparse

import matplotlib
matplotlib.use("Agg")

from pipelines import milestone1, milestone2


def main():
    parser = argparse.ArgumentParser(
        prog="python -m pipelines",
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("milestone", choices=("milestone1", "milestone2"))
    parser.add_argument("--force", action="store_true", help="recompute finished steps instead of reusing them")
    parser.add_argument(
        "--stage",
        choices=("all", "geometry", "ala2", "geodesics", "figures"),
        default="all",
        help="Milestone 2 stage to run (ignored for milestone1)",
    )
    args = parser.parse_args()
    if args.milestone == "milestone1":
        milestone1.run(force=args.force)
    else:
        milestone2.run(force=args.force, stage=args.stage)


if __name__ == "__main__":
    main()
