from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.data.build_manifest import build_star_manifest
from src.retrieval.build_faiss_index import build_indexes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local celebrity similarity indexes.")
    parser.add_argument("--config", default="configs/dev.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    manifest_path = Path(config["paths"]["embeddings_dir"]) / "star_manifest.csv"
    build_star_manifest(config["paths"]["stars_dir"], manifest_path)
    stats = build_indexes(args.config)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

