"""
Утилиты для работы с аудиофайлами (исправленная версия)
"""
import os
import re
import numpy as np
import logging
from typing import Optional, Dict, Tuple, Any
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

# Пробуем импортировать библиотеки для аудио
try:
    import soundfile as sf
    SF_AVAILABLE = True
except ImportError:
    SF_AVAILABLE = False
    logger.warning("soundfile не установлен. Рекомендуется: pip install soundfile")

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    logger.warning("librosa не установлен. Рекомендуется: pip install librosa")

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False


@dataclass
class AudioInfo:
    """Информация об аудиофайле"""
    duration: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    file_size_kb: Optional[float] = None
    is_valid: bool = False


class AudioLoader:
    """Загрузчик аудиофайлов с поддержкой разных бэкендов"""

    def __init__(self, target_sr: int = 16000):
        self.target_sr = target_sr
        self._check_backends()

    def _check_backends(self):
        """Проверка доступных бэкендов"""
        self.backends = []

        # soundfile - самый надёжный для WAV
        if SF_AVAILABLE:
            self.backends.append('soundfile')

        # librosa - хорошая альтернатива
        if LIBROSA_AVAILABLE:
            self.backends.append('librosa')

        # pydub - только если есть ffmpeg
        if PYDUB_AVAILABLE:
            try:
                # Проверяем, работает ли pydub
                AudioSegment.from_file
                self.backends.append('pydub')
            except:
                pass

        if not self.backends:
            logger.error("Нет доступных бэкендов для работы с аудио!")
            logger.error("Установите: pip install soundfile librosa")

    def get_info(self, filepath: str) -> AudioInfo:
        """Получение информации об аудиофайле"""
        info = AudioInfo()

        # Размер файла
        try:
            info.file_size_kb = os.path.getsize(filepath) / 1024
        except OSError:
            return info

        # Пробуем получить информацию через разные бэкенды
        for backend in self.backends:
            try:
                getattr(self, f'_get_info_{backend}')(filepath, info)
                if info.duration is not None:
                    info.is_valid = True
                    break
            except Exception as e:
                logger.debug(f"Бэкенд {backend} не смог прочитать {filepath}: {e}")
                continue

        return info

    def _get_info_soundfile(self, filepath: str, info: AudioInfo):
        """Получение информации через soundfile"""
        try:
            sf_info = sf.info(filepath)
            info.duration = sf_info.duration
            info.sample_rate = sf_info.samplerate
            info.channels = sf_info.channels
        except Exception:
            # Пробуем читать через soundfile с другими настройками
            try:
                data, samplerate = sf.read(filepath, dtype='float32', always_2d=False)
                info.duration = len(data) / samplerate
                info.sample_rate = samplerate
                info.channels = 1 if data.ndim == 1 else data.shape[1]
            except:
                raise

    def _get_info_librosa(self, filepath: str, info: AudioInfo):
        """Получение информации через librosa (исправлено)"""
        try:
            # Исправленный вызов для новой версии librosa
            import logging as lib_logging
            lib_logging.getLogger('librosa').setLevel(lib_logging.ERROR)

            # Используем path вместо filename для новых версий
            try:
                info.duration = librosa.get_duration(path=filepath)
            except TypeError:
                info.duration = librosa.get_duration(filename=filepath)

            # Загружаем короткий фрагмент для получения sample rate
            y, sr = librosa.load(filepath, sr=None, duration=0.1, mono=True)
            info.sample_rate = sr
            info.channels = 1
        except Exception:
            raise

    def _get_info_pydub(self, filepath: str, info: AudioInfo):
        """Получение информации через pydub"""
        try:
            audio = AudioSegment.from_file(filepath)
            info.duration = len(audio) / 1000.0
            info.sample_rate = audio.frame_rate
            info.channels = audio.channels
        except Exception:
            raise

    def load(self, filepath: str) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """Загрузка аудио в numpy массив"""
        for backend in self.backends:
            try:
                audio, sr = getattr(self, f'_load_{backend}')(filepath)
                if audio is not None:
                    return audio, sr
            except Exception as e:
                logger.debug(f"Бэкенд {backend} не смог загрузить {filepath}: {e}")
                continue

        return None, None

    def _load_soundfile(self, filepath: str) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """Загрузка через soundfile"""
        try:
            audio, sr = sf.read(filepath, dtype='float32', always_2d=False)

            # Конвертация в моно если стерео
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)

            # Ресемплинг если нужно
            if sr != self.target_sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
                sr = self.target_sr

            return audio.astype(np.float32), sr
        except Exception:
            raise

    def _load_librosa(self, filepath: str) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """Загрузка через librosa"""
        try:
            import logging as lib_logging
            lib_logging.getLogger('librosa').setLevel(lib_logging.ERROR)

            audio, sr = librosa.load(
                filepath,
                sr=self.target_sr,
                mono=True,
                res_type='kaiser_fast'
            )
            return audio.astype(np.float32), sr
        except Exception:
            raise

    def _load_pydub(self, filepath: str) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """Загрузка через pydub"""
        try:
            audio = AudioSegment.from_file(filepath)

            if audio.channels > 1:
                audio = audio.set_channels(1)
            if audio.frame_rate != self.target_sr:
                audio = audio.set_frame_rate(self.target_sr)

            samples = np.array(audio.get_array_of_samples())

            # Нормализация
            if audio.sample_width == 2:
                samples = samples / 32768.0
            elif audio.sample_width == 4:
                samples = samples / 2147483648.0
            elif audio.sample_width == 1:
                samples = (samples - 128) / 128.0

            return samples.astype(np.float32), self.target_sr
        except Exception:
            raise

    def extract_features(self, audio: np.ndarray) -> Dict[str, float]:
        """Извлечение признаков из аудио"""
        features = {}

        if audio is not None and len(audio) > 0:
            features['rms_energy'] = float(np.sqrt(np.mean(audio ** 2)))
            features['duration'] = len(audio) / self.target_sr

        return features


class FilenameParser:
    """Парсер имен файлов датасета"""

    def __init__(self, pattern: str = r'(\d+)-(\d+)-(male|female)-(\d+)'):
        self.pattern = re.compile(pattern)

    def parse(self, filename: str) -> Optional[Dict[str, Any]]:
        """Парсинг имени файла"""
        name = os.path.splitext(filename)[0]
        name = name.replace('famale', 'female')
        match = self.pattern.match(name)

        if match:
            return {
                'digit': int(match.group(1)),
                'age': int(match.group(2)),
                'gender': match.group(3),
                'repetition': int(match.group(4))
            }
        return None