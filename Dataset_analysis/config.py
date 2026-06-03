"""
Конфигурация проекта анализа датасета русских цифр
"""
import os
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class AudioConfig:
    """Настройки аудио"""
    SAMPLE_RATE: int = 16000
    DURATION_MIN: float = 0.3  # минимальная длительность в секундах
    DURATION_MAX: float = 3.0  # максимальная длительность в секундах
    SILENCE_THRESHOLD: float = 0.01  # порог тишины


@dataclass
class DatasetConfig:
    """Настройки датасета"""
    PATH: str = "C:/Users/Vechniy/PythonProject/PythonProject/data/archive/voice_0-9_RU"  # путь к датасету
    SUPPORTED_FORMATS: Tuple[str, ...] = ('.wav', '.mp3', '.ogg', '.flac', '.m4a')
    FILE_PATTERN: str = r'(\d+)-(\d+)-(male|female)-(\d+)'


@dataclass
class SplitConfig:
    """Настройки разделения данных"""
    TEST_SIZE: float = 0.2
    VAL_SIZE: float = 0.1
    RANDOM_STATE: int = 42
    MIN_SPEAKERS_FOR_SPEAKER_SPLIT: int = 5


@dataclass
class VisualizationConfig:
    """Настройки визуализации"""
    FIGURE_SIZE: Tuple[int, int] = (18, 12)
    DPI: int = 150
    COLORMAP: str = 'YlOrRd'
    GENDER_COLORS: Dict[str, str] = None

    def __post_init__(self):
        if self.GENDER_COLORS is None:
            self.GENDER_COLORS = {
                'male': '#4ECDC4',
                'female': '#FF6B6B'
            }


@dataclass
class OutputConfig:
    """Настройки вывода"""
    RESULTS_DIR: str = 'analysis_results'
    SAVE_METADATA: bool = True
    SAVE_PLOTS: bool = True
    SAVE_REPORT: bool = True
    SHOW_PLOTS: bool = True
    VERBOSE: bool = True


class Config:
    """Главный класс конфигурации"""

    def __init__(self):
        self.audio = AudioConfig()
        self.dataset = DatasetConfig()
        self.split = SplitConfig()
        self.viz = VisualizationConfig()
        self.output = OutputConfig()

    def update_path(self, new_path: str):
        """Обновление пути к датасету"""
        self.dataset.PATH = new_path

    @property
    def results_path(self) -> str:
        """Полный путь к результатам"""
        return os.path.join(os.getcwd(), self.output.RESULTS_DIR)