"""
Загрузчик датасета русских цифр
"""
import os
import pandas as pd
from typing import Optional, List, Tuple
from tqdm import tqdm
import logging

from audio_utils import AudioLoader, FilenameParser, AudioInfo
from config import DatasetConfig

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Загрузчик датасета"""

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.audio_loader = AudioLoader()
        self.parser = FilenameParser(config.FILE_PATTERN)
        self.errors: List[str] = []

    def load(self, dataset_path: Optional[str] = None) -> Optional[pd.DataFrame]:
        """
        Загрузка и парсинг датасета

        Args:
            dataset_path: путь к датасету (если None, используется из конфига)

        Returns:
            DataFrame с метаданными или None в случае ошибки
        """
        path = dataset_path or self.config.PATH

        if not self._validate_path(path):
            return None

        audio_files = self._find_audio_files(path)

        if not audio_files:
            logger.error("Аудиофайлы не найдены!")
            return None

        logger.info(f"Найдено {len(audio_files)} аудиофайлов")

        data = self._process_files(audio_files)

        if not data:
            logger.error("Не удалось обработать ни один файл!")
            return None

        df = pd.DataFrame(data)
        self._log_errors()

        return df

    def _validate_path(self, path: str) -> bool:
        """Проверка существования директории"""
        if not os.path.exists(path):
            logger.error(f"Директория не найдена: {path}")
            return False
        return True

    def _find_audio_files(self, path: str) -> List[str]:
        """Поиск всех аудиофайлов в директории"""
        audio_files = []

        for root, _, files in os.walk(path):
            for file in files:
                if file.lower().endswith(self.config.SUPPORTED_FORMATS):
                    audio_files.append(os.path.join(root, file))

        return audio_files

    def _process_files(self, audio_files: List[str]) -> List[dict]:
        """Обработка списка аудиофайлов"""
        data = []
        self.errors = []

        for filepath in tqdm(audio_files, desc="Обработка файлов"):
            record = self._process_single_file(filepath)
            if record:
                data.append(record)

        return data

    def _process_single_file(self, filepath: str) -> Optional[dict]:
        """Обработка одного файла"""
        filename = os.path.basename(filepath)

        # Парсинг имени
        parsed = self.parser.parse(filename)
        if not parsed:
            self.errors.append(f"Неверный формат имени: {filename}")
            return None

        # Получение информации
        info = self.audio_loader.get_info(filepath)

        if not info.is_valid:
            self.errors.append(f"Не удалось прочитать: {filename}")
            return None

        # Создание записи
        return {
            **parsed,
            'filepath': filepath,
            'filename': filename,
            'duration': info.duration,
            'sample_rate': info.sample_rate,
            'channels': info.channels,
            'size_kb': info.file_size_kb
        }

    def _log_errors(self):
        """Логирование ошибок"""
        if self.errors:
            logger.warning(f"Ошибок при загрузке: {len(self.errors)}")
            for error in self.errors[:5]:
                logger.warning(f"  - {error}")
            if len(self.errors) > 5:
                logger.warning(f"  ... и еще {len(self.errors) - 5}")