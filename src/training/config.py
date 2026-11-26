from dataclasses import dataclass
from pathlib import Path

# Корень проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Пути к данным и результатам
DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "logs"

TRAIN_INDEX = DATA_DIR / "train_index.npz"
TEST_INDEX = DATA_DIR / "test_index.npz"
CLASS_MAPPING = DATA_DIR / "class_mapping.json"


@dataclass
class TrainingConfig:
    # Dataset
    image_size: int = 64
    num_classes: int = 3926

    # Training
    batch_size: int = 64
    epochs: int = 30
    num_workers: int = 4

    # Optimizer
    learning_rate: float = 0.001
    weight_decay: float = 0.0001

    # Scheduler
    scheduler: str = "cosine"

    # Regularization
    dropout: float = 0.3
    early_stopping_patience: int = 5
    gradient_clip: float = 1.0

    # Hardware
    use_amp: bool = True
    pin_memory: bool = True

    # Reproducibility
    seed: int = 42

    # Logging
    log_interval: int = 100


def prepare_directories():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def validate_config(config: TrainingConfig):
    if config.num_classes <= 0:
        raise ValueError("num_classes must be positive")

    if config.batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if config.epochs <= 0:
        raise ValueError("epochs must be positive")

    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    if not TRAIN_INDEX.exists():
        raise FileNotFoundError(f"Train index not found: {TRAIN_INDEX}")

    if not TEST_INDEX.exists():
        raise FileNotFoundError(f"Test index not found: {TEST_INDEX}")
    if config.num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    if config.early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience must be positive")

    if config.log_interval <= 0:
        raise ValueError("log_interval must be positive")
        
    return True
