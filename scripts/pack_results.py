"""Pack compact raw logs, tables, figures, and visual artifacts for easy transfer back from 5090."""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create lightweight results_bundle.tar.gz without heavy checkpoints.")
    parser.add_argument("--results-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "results_bundle.tar.gz"))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    include_items = [
        "env_snapshot.json",
        "env_snapshot_2d.json",
        "env_snapshot_fmnist.json",
        "used_config_2d.json",
        "used_config_fmnist.json",
        "raw_logs",
        "tables",
        "figures",
        "artifacts",
    ]

    file_count = 0
    with tarfile.open(output_path, "w:gz") as tar:
        for item in include_items:
            p = results_dir / item
            if not p.exists():
                continue
            if p.is_file():
                tar.add(p, arcname=f"results/{item}")
                file_count += 1
            else:
                for sub in sorted(p.rglob("*")):
                    if sub.is_file():
                        # Exclude bulky real_test_features.npy if desired (only ~10MB; keeping it is fine, skip .pt)
                        if sub.suffix == ".pt":
                            continue
                        rel = sub.relative_to(results_dir)
                        tar.add(sub, arcname=f"results/{rel.as_posix()}")
                        file_count += 1

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[DONE] Packed {file_count} files -> {output_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
