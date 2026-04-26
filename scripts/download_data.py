"""
Download the H&M Personalized Fashion Recommendations dataset from Kaggle.

Replaces: the assumption in the original project that data is already uploaded
to Hopsworks or accessible via h_and_m_raw_data.extract_*() remote URLs.

Files downloaded
----------------
  data/
    articles.csv
    customers.csv
    transactions_train.csv
    images/        (optional — large, ~30 GB)

Usage
-----
  uv run python scripts/download_data.py

  # Skip the huge images archive (default):
  uv run python scripts/download_data.py

  # Include images:
  uv run python scripts/download_data.py --include-images

Kaggle credentials
------------------
  Set KAGGLE_USERNAME and KAGGLE_KEY in your .env file, or export them as
  environment variables.  To get your key:
    1. Log in at https://www.kaggle.com
    2. Click your profile photo → Settings → API → "Create New Token"
    3. A kaggle.json file downloads — copy the values into .env
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger

from recsys_local.config import settings

# ── constants ─────────────────────────────────────────────────────────────────

COMPETITION = "h-and-m-personalized-fashion-recommendations"
DATA_DIR = ROOT / "data"
REQUIRED_FILES = ["articles.csv", "customers.csv", "transactions_train.csv"]

MANUAL_DOWNLOAD_INSTRUCTIONS = """
Manual download instructions
─────────────────────────────
1. Accept the competition rules at:
   https://www.kaggle.com/competitions/{competition}/rules

2. Download the files directly from:
   https://www.kaggle.com/competitions/{competition}/data

3. Place these files in:
   {data_dir}/
     articles.csv
     customers.csv
     transactions_train.csv

4. Re-run the pipeline:
   make feature-engineering
""".format(competition=COMPETITION, data_dir=DATA_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _format_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def _all_required_present() -> bool:
    return all((DATA_DIR / f).exists() for f in REQUIRED_FILES)


def _check_credentials() -> tuple[str, str]:
    """
    Resolve Kaggle credentials from settings (which reads .env).
    Raises SystemExit with clear instructions if either value is missing.
    """
    username = settings.KAGGLE_USERNAME
    key = settings.KAGGLE_KEY.get_secret_value() if settings.KAGGLE_KEY else None

    missing: list[str] = []
    if not username:
        missing.append("KAGGLE_USERNAME")
    if not key:
        missing.append("KAGGLE_KEY")

    if missing:
        logger.error(
            f"Missing Kaggle credentials: {', '.join(missing)}\n\n"
            "To fix this:\n"
            "  1. Log in at https://www.kaggle.com\n"
            "  2. Go to: Settings → API → 'Create New Token'\n"
            "     This downloads a kaggle.json with your username and key.\n"
            "  3. Add them to your .env file:\n"
            f"       KAGGLE_USERNAME=your_username\n"
            f"       KAGGLE_KEY=your_api_key\n\n"
            + MANUAL_DOWNLOAD_INSTRUCTIONS
        )
        sys.exit(1)

    return username, key


def _inject_credentials(username: str, key: str) -> None:
    """
    Inject credentials into the environment so the kaggle SDK picks them up.
    The kaggle package reads KAGGLE_USERNAME / KAGGLE_KEY from os.environ.
    """
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key


def _extract_zip(zip_path: Path, dest: Path, include_images: bool) -> list[Path]:
    """
    Extract a zip archive to dest/, optionally skipping the images/ subtree.
    Returns the list of extracted file paths.
    """
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for member in members:
            if not include_images and member.startswith("images"):
                continue
            target = dest / member
            if target.exists():
                logger.debug(f"  Already extracted: {member} — skipping")
                extracted.append(target)
                continue
            logger.debug(f"  Extracting: {member}")
            zf.extract(member, dest)
            extracted.append(target)
    return extracted


def _print_file_summary(files: list[Path]) -> None:
    logger.info("Downloaded files:")
    for f in sorted(files):
        if f.is_file():
            size = _format_size(f.stat().st_size)
            logger.info(f"  {f.relative_to(ROOT)}  ({size})")


# ─────────────────────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────────────────────

def download(include_images: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ── fast path: everything already exists ──────────────────────────────────
    if _all_required_present():
        logger.info("All required files already present — skipping download.")
        files = [DATA_DIR / f for f in REQUIRED_FILES if (DATA_DIR / f).exists()]
        _print_file_summary(files)
        return

    # ── validate credentials before touching the network ─────────────────────
    username, key = _check_credentials()
    _inject_credentials(username, key)

    # ── import kaggle (deferred so missing install gives a clean error) ────────
    try:
        import kaggle  # noqa: PLC0415  (deferred import intentional)
        from kaggle.api.kaggle_api_extended import KaggleApiExtended  # noqa: PLC0415
    except ImportError:
        logger.error(
            "The 'kaggle' package is not installed.\n"
            "Run:  uv sync --project pyproject_local.toml\n"
            "Then retry."
        )
        sys.exit(1)

    api = KaggleApiExtended()
    api.authenticate()

    # ── check which required files are still missing ──────────────────────────
    missing = [f for f in REQUIRED_FILES if not (DATA_DIR / f).exists()]
    logger.info(
        f"Downloading {len(missing)} missing file(s) from Kaggle "
        f"competition '{COMPETITION}' …"
    )
    logger.info(f"  Destination: {DATA_DIR}")

    # ── download competition files ────────────────────────────────────────────
    try:
        api.competition_download_files(
            competition=COMPETITION,
            path=str(DATA_DIR),
            quiet=False,
            force=False,
        )
    except Exception as exc:
        exc_str = str(exc)

        if "403" in exc_str or "Forbidden" in exc_str:
            logger.error(
                "HTTP 403 — Kaggle rejected the download request.\n\n"
                "This almost always means you have not accepted the competition rules yet.\n\n"
                "To fix this:\n"
                "  1. Visit the competition page:\n"
                f"     https://www.kaggle.com/competitions/{COMPETITION}/rules\n"
                "  2. Scroll to the bottom and click 'I Understand and Accept'.\n"
                "  3. Re-run this script.\n\n"
                + MANUAL_DOWNLOAD_INSTRUCTIONS
            )
            sys.exit(1)

        if "401" in exc_str or "Unauthorized" in exc_str:
            logger.error(
                "HTTP 401 — Kaggle credentials are invalid.\n\n"
                "Double-check that KAGGLE_USERNAME and KAGGLE_KEY in your .env\n"
                "match the values in the kaggle.json you downloaded from\n"
                "https://www.kaggle.com (Settings → API → Create New Token).\n\n"
                + MANUAL_DOWNLOAD_INSTRUCTIONS
            )
            sys.exit(1)

        logger.error(
            f"Kaggle API error: {exc}\n\n"
            + MANUAL_DOWNLOAD_INSTRUCTIONS
        )
        sys.exit(1)

    # ── extract any zip archives ──────────────────────────────────────────────
    all_extracted: list[Path] = []
    for zip_path in sorted(DATA_DIR.glob("*.zip")):
        logger.info(f"Extracting {zip_path.name} ({_format_size(zip_path.stat().st_size)}) …")
        extracted = _extract_zip(zip_path, DATA_DIR, include_images=include_images)
        all_extracted.extend(extracted)
        logger.info(f"  Extracted {len(extracted)} file(s) from {zip_path.name}")

    # ── verify required files are present ────────────────────────────────────
    logger.info("Verifying required files …")
    verification_failed = False
    for filename in REQUIRED_FILES:
        path = DATA_DIR / filename
        if path.exists():
            logger.info(f"  {filename}  ({_format_size(path.stat().st_size)})  ✓")
        else:
            logger.error(f"  {filename}  MISSING ✗")
            verification_failed = True

    if verification_failed:
        logger.error(
            "One or more required files are missing after download.\n"
            "The zip archive may have a different internal structure than expected.\n\n"
            + MANUAL_DOWNLOAD_INSTRUCTIONS
        )
        sys.exit(1)

    # ── summary ───────────────────────────────────────────────────────────────
    csv_files = [DATA_DIR / f for f in REQUIRED_FILES]
    zip_files = list(DATA_DIR.glob("*.zip"))
    _print_file_summary(csv_files + zip_files)
    logger.info("Download complete.  Next step → make feature-engineering")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the H&M dataset from Kaggle.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--include-images",
        action="store_true",
        default=False,
        help=(
            "Also extract the images/ archive (~30 GB). "
            "Not required for training — only for the Streamlit UI thumbnails."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    download(include_images=args.include_images)
