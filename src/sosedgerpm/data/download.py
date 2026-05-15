import os
import subprocess
import argparse
from pathlib import Path
from loguru import logger
 
def download_ptbxl(target_dir: Path) -> Path:
    """
    Downloads the PTB-XL dataset from Kaggle.
 
    Args:
        target_dir: Directory to download and unzip the dataset.
 
    Returns:
        Path to the unzipped dataset directory.
 
    Raises:
        RuntimeError: If Kaggle credentials are missing or download fails.
    """
    if not os.getenv("KAGGLE_USERNAME") or not os.getenv("KAGGLE_KEY"):
        logger.error("Kaggle credentials (KAGGLE_USERNAME, KAGGLE_KEY) are missing in environment.")
        raise RuntimeError("Kaggle credentials missing.")
 
    dataset = "khyeh0719/ptb-xl-dataset"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting download of {dataset} to {target_dir}")
    
    try:
        # Download and unzip
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset, "-p", str(target_dir), "--unzip"],
            check=True
        )
        logger.success(f"Successfully downloaded and unzipped {dataset}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Kaggle CLI failed: {e}")
        raise RuntimeError(f"Failed to download dataset {dataset}") from e
 
    return target_dir
 
def download_mitbih(target_dir: Path) -> Path:
    """
    Downloads the MIT-BIH Arrhythmia Database from Kaggle.
 
    Args:
        target_dir: Directory to download and unzip the dataset.
 
    Returns:
        Path to the unzipped dataset directory.
    """
    if not os.getenv("KAGGLE_USERNAME") or not os.getenv("KAGGLE_KEY"):
        logger.error("Kaggle credentials (KAGGLE_USERNAME, KAGGLE_KEY) are missing in environment.")
        raise RuntimeError("Kaggle credentials missing.")
 
    dataset = "mondejar/mitbih-database"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting download of {dataset} to {target_dir}")
    
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset, "-p", str(target_dir), "--unzip"],
            check=True
        )
        logger.success(f"Successfully downloaded and unzipped {dataset}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Kaggle CLI failed: {e}")
        raise RuntimeError(f"Failed to download dataset {dataset}") from e
 
    return target_dir
 
def main():
    parser = argparse.ArgumentParser(description="SOS-EdgeRPM Data Downloader")
    parser.add_argument("dataset", choices=["ptbxl", "mitbih"], help="Dataset to download")
    parser.add_argument("--dir", type=str, help="Target directory (defaults to data/raw/<dataset>)")
    args = parser.parse_args()
 
    if args.dir:
        target_path = Path(args.dir)
    else:
        target_path = Path(f"data/raw/{args.dataset}")
 
    if args.dataset == "ptbxl":
        download_ptbxl(target_path)
    elif args.dataset == "mitbih":
        download_mitbih(target_path)
 
if __name__ == "__main__":
    main()
