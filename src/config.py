"""Конфигурация с абсолютными путями"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf

# ============================================================
# УКАЖИТЕ ВАШИ ПУТИ ЗДЕСЬ
# ============================================================
BASE_DIR = Path(r"C:\Users\Vechniy\PythonProject\PythonProject\Dataset_analysis")

TRAIN_CSV = BASE_DIR / "analysis_results" / "train_data.csv"
VAL_CSV = BASE_DIR / "analysis_results" / "val_data.csv"
TEST_CSV = BASE_DIR / "analysis_results" / "test_data.csv"

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
# ============================================================

@dataclass
class AudioConfig:
    SAMPLE_RATE: int = 16000
    N_MFCC: int = 13
    N_FFT: int = 512
    HOP_LENGTH: int = 256
    MAX_TIME_STEPS: int = 128
    TARGET_LENGTH: int = 16000

@dataclass
class ModelConfig:
    INPUT_SHAPE: tuple = (13, 128, 1)
    NUM_CLASSES: int = 10
    CNN_FILTERS: List[int] = field(default_factory=lambda: [32, 64, 128])
    DENSE_UNITS: List[int] = field(default_factory=lambda: [256, 128])

@dataclass
class TrainingConfig:
    BATCH_SIZE: int = 32
    EPOCHS: int = 10
    LEARNING_RATE: float = 0.001
    EARLY_STOP_PATIENCE: int = 10
    REDUCE_LR_PATIENCE: int = 5
    REDUCE_LR_FACTOR: float = 0.5
    MIN_LR: float = 1e-6

class Config:
    def __init__(self):
        self.audio = AudioConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()

        # Абсолютные пути
        self.train_path = str(TRAIN_CSV)
        self.val_path = str(VAL_CSV)
        self.test_path = str(TEST_CSV)
        self.model_dir = str(MODEL_DIR)
        self.results_dir = str(RESULTS_DIR)

        self.device = self._setup_device()
        self.class_names = [
            'ноль', 'один', 'два', 'три', 'четыре',
            'пять', 'шесть', 'семь', 'восемь', 'девять'
        ]

        self._create_dirs()
        self._validate_paths()

    def _create_dirs(self):
        """Создание директорий"""
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

    def _validate_paths(self):
        """Проверка существования файлов"""
        print("\n" + "="*60)
        print("📁 ПРОВЕРКА ФАЙЛОВ")
        print("="*60)

        files = {
            'Train CSV': self.train_path,
            'Val CSV': self.val_path,
            'Test CSV': self.test_path
        }

        all_exist = True
        for name, path in files.items():
            exists = os.path.exists(path)
            status = "✓" if exists else "❌"
            print(f"  {status} {name}: {path}")
            if not exists:
                all_exist = False

        if not all_exist:
            print("\n❌ НЕ НАЙДЕНЫ ФАЙЛЫ ДАННЫХ!")
            print("Укажите правильные пути в config.py:")
            print(f"  TRAIN_CSV = r'C:\\полный\\путь\\train_data.csv'")
            exit(1)

        print(f"\n  Модели: {self.model_dir}")
        print(f"  Результаты: {self.results_dir}")

    def _setup_device(self):
        """Определение устройства"""
        print("\n" + "="*60)
        print("💻 УСТРОЙСТВО")
        print("="*60)

        try:
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"  ✓ GPU: {len(gpus)} устройств")
                return 'GPU'
        except:
            pass

        print("  ℹ️ CPU")
        return 'CPU'