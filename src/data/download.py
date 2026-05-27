"""Download NHANES XPT files from the CDC website."""

import logging
import os
from pathlib import Path

import pandas as pd
import requests
import yaml
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("download.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

_CHUNK_SIZE = 8192
_MIN_FILE_BYTES = 1024


class DownloadError(Exception):
    pass


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_download_manifest(config: dict) -> list[dict]:
    """Return a list of {cycle, component, url, local_path} dicts for all NHANES files."""
    raw_root = Path(config["paths"]["data_raw"])
    manifest = []
    for cycle, cycle_cfg in config["nhanes"]["cycles"].items():
        base_url = cycle_cfg["base_url"].rstrip("/")
        cycle_dir = raw_root / cycle
        for component, filename in cycle_cfg["files"].items():
            manifest.append(
                {
                    "cycle": cycle,
                    "component": component,
                    "url": f"{base_url}/{filename}",
                    "local_path": cycle_dir / filename,
                }
            )
    return manifest


def download_file(url: str, local_path: Path, overwrite: bool = False) -> bool:
    """
    Stream-download a single XPT file.

    Returns True if downloaded, False if skipped (already exists).
    Raises DownloadError on HTTP error or empty file.
    """
    if local_path.exists() and not overwrite:
        logger.debug("Skipping (exists): %s", local_path)
        return False

    local_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, local_path)

    try:
        response = requests.get(url, stream=True, timeout=120)
    except requests.RequestException as exc:
        raise DownloadError(f"Request failed for {url}: {exc}") from exc

    if response.status_code != 200:
        raise DownloadError(
            f"HTTP {response.status_code} for {url}"
        )

    with open(local_path, "wb") as fh:
        for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
            if chunk:
                fh.write(chunk)

    size = os.path.getsize(local_path)
    if size < _MIN_FILE_BYTES:
        local_path.unlink(missing_ok=True)
        raise DownloadError(f"File too small ({size} bytes) — likely a 404 page: {url}")

    return True


def download_all(config: dict, overwrite: bool = False) -> pd.DataFrame:
    """
    Download all NHANES XPT files listed in config.

    Returns a summary DataFrame: [cycle, component, status, file_size_kb, local_path].
    """
    manifest = build_download_manifest(config)
    records = []

    for entry in tqdm(manifest, desc="Downloading NHANES files"):
        local_path = Path(entry["local_path"])
        try:
            downloaded = download_file(entry["url"], local_path, overwrite=overwrite)
            status = "downloaded" if downloaded else "skipped"
        except DownloadError as exc:
            logger.warning("FAILED: %s — %s", entry["url"], exc)
            status = f"error: {exc}"

        size_kb = round(local_path.stat().st_size / 1024, 1) if local_path.exists() else 0
        records.append(
            {
                "cycle": entry["cycle"],
                "component": entry["component"],
                "status": status,
                "file_size_kb": size_kb,
                "local_path": str(local_path),
            }
        )

    summary = pd.DataFrame(records)
    logger.info(
        "Download complete. %d downloaded, %d skipped, %d errors.",
        (summary["status"] == "downloaded").sum(),
        (summary["status"] == "skipped").sum(),
        summary["status"].str.startswith("error").sum(),
    )
    return summary
