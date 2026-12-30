#!/usr/bin/env python3

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from uavdamage._logging import get_logger

logger = get_logger(__name__)


REPO_ID = "CRASAR/CRASAR-U-DROIDs"
REPO_TYPE = "dataset"
DEFAULT_REVISION = "c3f5421e1167bb7e88a765e3afa38bebd9898479"


def main():
    parser = argparse.ArgumentParser(
        description="Download explicitly approved files from CRASAR-U-DROIDs."
    )

    parser.add_argument(
        "--repo-file",
        action="append",
        required=True,
        help=(
            "Path of one file inside the Hugging Face dataset repository. "
            "Repeat this option to download multiple approved files."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/crasar"),
        help="Local output directory.",
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="Pinned CRASAR dataset revision.",
    )

    args = parser.parse_args()

    logger.info("Downloading approved CRASAR files")
    logger.info("---------------------------------")
    logger.info(f"Revision: {args.revision}")
    for repo_file in args.repo_file:
        output_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                repo_type=REPO_TYPE,
                filename=repo_file,
                revision=args.revision,
                local_dir=args.output_dir,
            )
        )
        logger.info(f"Repo file: {repo_file}")
        logger.info(f"Local path: {output_path}")
        logger.info(f"Size bytes: {output_path.stat().st_size}")


if __name__ == "__main__":
    main()
