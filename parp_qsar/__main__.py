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
        help="Compare linear regression, random forest, and a neural net on LASSO features.",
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
        )
    elif args.command == "explain":
        from parp_qsar.explain import explain

        explain()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
