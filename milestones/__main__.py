"""Reproduce the results of one milestone.

    python -m milestones milestone1            # Müller–Brown data, model, metrics, figures + alanine overview
    python -m milestones milestone2            # geometry check, alanine denoiser, geodesics, transition paths, figures
    python -m milestones milestone2 --force    # recompute everything instead of reusing finished steps
"""
import argparse

import matplotlib
matplotlib.use("Agg")

from milestones import milestone1, milestone2

MILESTONES = {"milestone1": milestone1.run, "milestone2": milestone2.run}


def main():
    parser = argparse.ArgumentParser(prog="python -m milestones", description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("milestone", choices=sorted(MILESTONES))
    parser.add_argument("--force", action="store_true", help="recompute finished steps instead of reusing them")
    args = parser.parse_args()
    MILESTONES[args.milestone](force=args.force)


if __name__ == "__main__":
    main()
