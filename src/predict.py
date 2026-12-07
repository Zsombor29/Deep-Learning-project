from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from gui_inference import make_prediction  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "MOHO-kimenetek becslése a mentett modellekkel. Alapértelmezésben "
            "kizárólag a validáció alapján kiválasztott modellt futtatja."
        )
    )
    parser.add_argument("--model", choices=["ER", "BA", "MBA"], required=True)
    parser.add_argument("--vertices", type=int, required=True)
    parser.add_argument("--edges", type=int, required=True)
    parser.add_argument("--m", type=float, required=True)
    parser.add_argument("--full-amount", type=float, required=True)
    parser.add_argument(
        "--split-strategy", choices=["auto", "unseen_condition", "random_stratified"],
        default="auto",
        help="auto automatikusan választ a bemeneti feltételek alapján; a másik két értékkel felülbírálható.",
    )
    parser.add_argument(
        "--compare-all", action="store_true",
        help="A kísérleti MLP-modelleket is megjeleníti; ezek nem az ajánlott becslések.",
    )
    args = parser.parse_args()

    try:
        result = make_prediction(
            ROOT, args.model, args.vertices, args.edges, args.m, args.full_amount,
            architectures=(
                ["RandomForest", "CompactMLP", "DeepMLP", "CompactMLP_tuned"]
                if args.compare_all else None
            ),
            split_strategy=args.split_strategy,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    print("\nBecsült MOHO-kimenetek (nem helyettesítik a MOHO tényleges futtatását):")
    if args.compare_all:
        print(f"MÓD: kísérleti összehasonlítás ({args.split_strategy}) – a validációs győztes mellett a többi modell kutatási célú.\n")
    else:
        print(f"MÓD: validáció alapján kiválasztott modellek ({result['Felosztás'].iloc[0]}).\n")

    for target in result["target"].drop_duplicates():
        subset = result[result["target"] == target]
        print(f"{subset.iloc[0]['Célváltozó']} ({target})")
        for _, row in subset.iterrows():
            print(f"  {row['Modell']:18s}: {row['Becslés']:,.3f} {row['Mértékegység']}")
        print()


if __name__ == "__main__":
    main()
