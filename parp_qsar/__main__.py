"""Command line entry point for the PARP1 QSAR pipeline."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parp_qsar",
        description="Prepare PARP1 descriptors and compare QSAR regression models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_cmd = commands.add_parser(
        "prepare",
        help="Clean the descriptor workbook and write outputs/clean_descriptor_data.csv.",
    )
    prepare_cmd.add_argument(
        "--recompute-descriptors",
        action="store_true",
        help="Rebuild 2D Mordred descriptors from the BindingDB and ChEMBL tables.",
    )

    train_cmd = commands.add_parser(
        "train",
        help=(
            "Compare six regressors on Morgan fingerprints and RFECV descriptors, "
            "and score regression and strong-binder ranking metrics."
        ),
    )
    train_cmd.add_argument(
        "--scaffold",
        action="store_true",
        help=(
            "Validate with a 5-fold Bemis–Murcko scaffold split. "
            "Feature selection is fit on each training fold only."
        ),
    )
    train_cmd.add_argument("--pca", action="store_true", help="Also evaluate PCA features.")
    train_cmd.add_argument("--rfe", action="store_true", help="Also evaluate RFECV features.")
    train_cmd.add_argument("--fbed", action="store_true", help="Also evaluate FBED features.")
    train_cmd.add_argument("--omp", action="store_true", help="Also evaluate OMP features.")
    train_cmd.add_argument("--svr", action="store_true", help="Include an RBF SVR in the comparison.")
    train_cmd.add_argument("--tsne", action="store_true", help="Save a 3D t-SNE plot of the descriptors.")
    train_cmd.add_argument(
        "--shap",
        action="store_true",
        help="After training, fit the LASSO random forest and write SHAP outputs.",
    )

    commands.add_parser(
        "explain",
        help="Fit the LASSO random forest and write SHAP values plus prediction plots.",
    )
    fit_cmd = commands.add_parser(
        "fit",
        help=(
            "Fit a Morgan-fingerprint random forest on every PARP inhibitor "
            "and save it as joblib."
        ),
    )
    fit_cmd.add_argument(
        "--output",
        default=None,
        help="Joblib path. Defaults to outputs/morgan_random_forest.joblib.",
    )
    screen_cmd = commands.add_parser(
        "screen",
        help="Rank a SMILES library with the Morgan random forest and keep the top slice.",
    )
    screen_cmd.add_argument(
        "--library",
        default=None,
        help="CSV with a smiles column. Defaults to data/coconut.csv.",
    )
    screen_cmd.add_argument(
        "--fraction",
        type=float,
        default=0.01,
        help="Fraction of the library to keep, highest predicted pKi first. Default: 0.01.",
    )
    screen_cmd.add_argument(
        "--model",
        default=None,
        help="Joblib bundle from fit. Defaults to outputs/morgan_random_forest.joblib.",
    )
    screen_cmd.add_argument(
        "--output",
        default=None,
        help="Ranked CSV. Defaults to outputs/coconut_top1.csv.",
    )

    receptor_cmd = commands.add_parser(
        "prepare-receptor",
        help="Keep 7KK5 chain A and prepare the PARP1 Vina and rDock receptor.",
    )
    receptor_cmd.add_argument("--outdir", default=None, help="Receptor directory.")
    receptor_cmd.add_argument("--rdock-root", default=None, help="rDock installation prefix.")
    receptor_cmd.add_argument("--box-size", type=float, default=None, help="Cubic Vina box edge in angstroms.")
    receptor_cmd.add_argument("--skip-rdock", action="store_true", help="Prepare the Vina receptor only.")
    receptor_cmd.add_argument(
        "--drop-waters",
        action="store_true",
        help="Leave the receptor dry. Site waters are kept by default.",
    )

    dock_cmd = commands.add_parser(
        "dock",
        help=(
            "Dock the COCONUT shortlist and known PARP inhibitors with Vina and rDock, "
            "then rescore poses with MM/GBSA."
        ),
    )
    dock_cmd.add_argument(
        "--input",
        default=None,
        help="Ligand CSV. Default: build outputs/docking/parp1_library.csv from the shortlist and references.",
    )
    dock_cmd.add_argument("--outdir", default=None, help="Docking output directory.")
    dock_cmd.add_argument("--receptors", default=None, help="receptors.json from prepare-receptor.")
    dock_cmd.add_argument("--rdock-root", default=None, help="rDock installation prefix.")
    dock_cmd.add_argument("--vina", default=None, help="AutoDock Vina executable.")
    dock_cmd.add_argument("--limit", type=int, default=None, help="Dock only the first N ligands.")
    dock_cmd.add_argument("--workers", type=int, default=None, help="Process pool size.")
    dock_cmd.add_argument("--cpu-per-job", type=int, default=None, help="Vina CPUs inside each worker.")
    dock_cmd.add_argument("--exhaustiveness", type=int, default=None, help="Vina exhaustiveness.")
    dock_cmd.add_argument("--resume", action="store_true", help="Reuse matching checkpoint successes.")
    dock_cmd.add_argument("--save-poses", action="store_true", help="Write retained poses.")
    dock_cmd.add_argument(
        "--skip-mmgbsa",
        action="store_true",
        help="Rank poses by the docking score instead of MM/GBSA.",
    )
    dock_cmd.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate receptors and binaries, then exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        from parp_qsar.prepare import prepare

        prepare(recompute_descriptors=args.recompute_descriptors)
    elif args.command == "train":
        from parp_qsar.models import train

        train(
            pca=args.pca,
            rfe=args.rfe,
            fbed=args.fbed,
            omp=args.omp,
            svr=args.svr,
            tsne=args.tsne,
            run_shap=args.shap,
            scaffold=args.scaffold,
        )
    elif args.command == "explain":
        from parp_qsar.explain import explain

        explain()
    elif args.command == "fit":
        from pathlib import Path

        from parp_qsar.models import fit_morgan_random_forest

        output = Path(args.output) if args.output else None
        fit_morgan_random_forest(output_path=output)
    elif args.command == "screen":
        from pathlib import Path

        from parp_qsar.models import rank_library

        rank_library(
            library_path=Path(args.library) if args.library else None,
            model_path=Path(args.model) if args.model else None,
            output_path=Path(args.output) if args.output else None,
            fraction=args.fraction,
        )
    elif args.command == "prepare-receptor":
        from parp_qsar.docking.prepare_receptors import main as prepare_receptor

        argv = []
        if args.outdir:
            argv.extend(["--outdir", args.outdir])
        if args.rdock_root:
            argv.extend(["--rdock-root", args.rdock_root])
        if args.box_size is not None:
            argv.extend(["--box-size", str(args.box_size)])
        if args.skip_rdock:
            argv.append("--skip-rdock")
        if args.drop_waters:
            argv.append("--drop-waters")
        return prepare_receptor(argv)
    elif args.command == "dock":
        from pathlib import Path

        import pandas as pd

        from parp_qsar.docking.dual_engine_docking import main as dock
        from parp_qsar.docking.library import write_docking_library

        library = Path(args.input) if args.input else write_docking_library()
        columns = set(pd.read_csv(library, nrows=0).columns)
        carry = [name for name in ("set", "predicted_pKi", "Ki (nM)") if name in columns]
        argv = ["--input", str(library)]
        if carry:
            argv.append("--carry-cols")
            argv.extend(carry)
        if args.outdir:
            argv.extend(["--outdir", args.outdir])
        if args.receptors:
            argv.extend(["--receptors", args.receptors])
        if args.rdock_root:
            argv.extend(["--rdock-root", args.rdock_root])
        if args.vina:
            argv.extend(["--vina", args.vina])
        if args.limit is not None:
            argv.extend(["--limit", str(args.limit)])
        if args.workers is not None:
            argv.extend(["--workers", str(args.workers)])
        if args.cpu_per_job is not None:
            argv.extend(["--cpu-per-job", str(args.cpu_per_job)])
        if args.exhaustiveness is not None:
            argv.extend(["--exhaustiveness", str(args.exhaustiveness)])
        if args.resume:
            argv.append("--resume")
        if args.save_poses:
            argv.append("--save-poses")
        if args.skip_mmgbsa:
            argv.append("--skip-mmgbsa")
        if args.preflight_only:
            argv.append("--preflight-only")
        return dock(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
