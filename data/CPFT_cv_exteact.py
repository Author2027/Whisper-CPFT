"""Export Whisper features with the Stage 3 checkpoint from each requested fold."""

if __package__:
    from .feature_cv_extract import export_features
    from .generate_five_folds import check_all_folds, cpft_arguments, dataset_lock, read_fold, require_cpft_stage
else:
    from feature_cv_extract import export_features
    from generate_five_folds import check_all_folds, cpft_arguments, dataset_lock, read_fold, require_cpft_stage


def extract_fold_features(work, dataset, fold, layer, unfreeze, whisper_model):
    cohort, manifest = read_fold(work, dataset, fold)
    stage = require_cpft_stage(work, dataset, layer, unfreeze, "stage3", cohort, manifest, whisper_model)
    return export_features(work, dataset, layer, whisper_model, cohort=cohort, fold=manifest,
                           unfreeze=unfreeze, checkpoint=stage / "last.ckpt")


def main():
    args = cpft_arguments(__doc__)
    with dataset_lock(args.work, args.dataset):
        check_all_folds(args.work, args.dataset)
        counts = range(1, args.layer + 1) if args.unfreeze is None else (args.unfreeze,)
        for unfreeze in counts:
            for fold in sorted(set(args.fold)):
                print(extract_fold_features(args.work, args.dataset, fold, args.layer, unfreeze, args.whisper_model))


if __name__ == "__main__":
    main()
