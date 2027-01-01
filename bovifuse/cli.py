import argparse
import json
from pathlib import Path
from .figures import ALL_FIGURES, generate_figures, generate_readme_assets
from .metrics import evaluate_predictions, verify_all
from .model import ARMS_6, run_bovifuse, run_mrh, run_rf, run_spectral

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bovifuse", description="BoviFuse training, verification, and figures for tail-mounted IMU lying detection.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (
        ("verify", "Verify statistical tables and mathematical invariants from frozen data."),
        ("figures", "Generate manuscript data figures."),
        ("all", "Run verification and generate all manuscript data figures."),
    ):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        if name != "verify":
            p.add_argument("--out", type=Path, default=Path("figures"))
        if name == "figures":
            p.add_argument("--only", nargs="+", choices=ALL_FIGURES, default=None)
            p.add_argument("--readme-assets", type=Path, default=None)

    p_rec = sub.add_parser("recompute", help="Recompute BoviFuse, RF, MRH, spectral audits, or prediction summaries from staged arrays.")
    p_rec.add_argument("--task", choices=("bovifuse", "rf", "mrh", "spectral", "eval"), required=True)
    p_rec.add_argument("--stage-dir", type=Path, required=True)
    p_rec.add_argument("--out", type=Path, default=Path("runs"))
    p_rec.add_argument("--boundaries", nargs="+", default=["causal"], choices=("constant", "reflect", "context", "causal"))
    p_rec.add_argument("--arms", nargs="+", default=list(ARMS_6))
    p_rec.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p_rec.add_argument("--conv-pad", choices=("reflect", "zero"), default="reflect")
    p_rec.add_argument("--branch", choices=("none", "acc_mean", "gyro_mean", "six_mean", "six_sd", "all12"), default="all12")
    p_rec.add_argument("--alpha", type=float, default=0.25)
    p_rec.add_argument("--segments", type=Path, default=None)
    p_rec.add_argument("--n-jobs", type=int, default=4)
    p_rec.add_argument("--preds", nargs="+", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd in ("verify", "all"):
        print(json.dumps(verify_all(args.data_dir), indent=2))
    if args.cmd in ("figures", "all"):
        made = generate_figures(args.data_dir, args.out, getattr(args, "only", None))
        print(f"Generated {len(made)} figures in {args.out}")
        if getattr(args, "readme_assets", None):
            assets = generate_readme_assets(args.data_dir, args.readme_assets)
            print(f"Generated {len(assets)} README assets in {args.readme_assets}")
    if args.cmd == "recompute":
        if args.task == "bovifuse":
            res = run_bovifuse(args.stage_dir, args.out, args.boundaries, args.arms, args.seeds,
                               args.conv_pad, args.branch, args.alpha, args.segments)
        elif args.task == "rf":
            res = run_rf(args.stage_dir, args.out, args.boundaries, args.arms, args.seeds, args.n_jobs)
        elif args.task == "mrh":
            res = run_mrh(args.stage_dir, args.out, args.boundaries, args.arms, args.seeds, args.n_jobs)
        elif args.task == "spectral":
            res = run_spectral(args.stage_dir, args.boundaries)
        else:
            if not args.preds:
                ap.error("--preds is required for --task eval")
            meta_p = args.stage_dir / "farm2_nwafu" / "meta.json"
            if not meta_p.is_file():
                meta_p = args.stage_dir / "meta_new.json"
            _, res = evaluate_predictions(args.preds, meta_p)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
