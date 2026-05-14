import os
import subprocess
from pathlib import Path
from loguru import logger
 
def download_from_kaggle(dataset_name: str, download_path: Path) -> None:
    """
    Downloads a dataset from Kaggle using the Kaggle CLI.
    """
    logger.info(f"Downloading {dataset_name} to {download_path}")
    download_path.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_name, "-p", str(download_path), "--unzip"],
            check=True
        )
        logger.success(f"Successfully downloaded {dataset_name}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to download {dataset_name}: {e}")
