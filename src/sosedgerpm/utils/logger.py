import sys
from loguru import logger
from pathlib import Path
 
def get_logger(name: str, log_dir: Path = Path("results/logs")):
    """
    Configures and returns a loguru logger instance.
 
    Args:
        name: The name of the module.
        log_dir: Directory to save log files.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Remove default handler
    logger.remove()
    
    # Add console handler
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO",
    )
    
    # Add file handler with rotation and retention
    logger.add(
        log_dir / "sos_edgerpm_{time}.log",
        rotation="50 MB",
        retention="14 days",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
    )
    
    return logger.bind(module=name)
