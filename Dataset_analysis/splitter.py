"""
Модуль разделения датасета на обучающую, валидационную и тестовую выборки
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Dict, Tuple
import logging

from config import SplitConfig

logger = logging.getLogger(__name__)


class DatasetSplitter:
    """Класс для разделения датасета"""

    def __init__(self, config: SplitConfig):
        self.config = config

    def split(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Разделение датасета на train/val/test

        Автоматически выбирает стратегию в зависимости от размера датасета
        """
        # Добавляем идентификатор диктора
        df = df.copy()
        df['speaker_id'] = df.apply(
            lambda x: f"{x['age']}_{x['gender']}", axis=1
        )

        n_speakers = df['speaker_id'].nunique()
        n_samples = len(df)

        logger.info(f"Разделение датасета: {n_samples} записей, {n_speakers} дикторов")

        # Выбор стратегии
        if n_speakers <= 1 or n_samples < 10:
            strategy = 'sample_level'
        elif n_speakers < self.config.MIN_SPEAKERS_FOR_SPEAKER_SPLIT:
            strategy = 'stratified'
        else:
            strategy = 'speaker_level'

        logger.info(f"Выбрана стратегия: {strategy}")

        # Применение стратегии
        if strategy == 'sample_level':
            train_df, val_df, test_df = self._split_by_samples(df)
        elif strategy == 'stratified':
            train_df, val_df, test_df = self._split_stratified(df)
        else:
            train_df, val_df, test_df = self._split_by_speakers(df)

        # Очистка
        for d in [train_df, val_df, test_df]:
            d.drop('speaker_id', axis=1, inplace=True)

        return {
            'ОБУЧЕНИЕ': train_df,
            'ВАЛИДАЦИЯ': val_df,
            'ТЕСТ': test_df
        }

    def _split_by_samples(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, ...]:
        """Разделение на уровне отдельных записей"""
        test_size = self.config.TEST_SIZE
        val_size = self.config.VAL_SIZE

        # Проверка минимального размера
        if len(df) < 3:
            logger.warning("Очень маленький датасет!")
            return df, df, df

        # Разделение train/test
        train_val, test = train_test_split(
            df, test_size=test_size,
            random_state=self.config.RANDOM_STATE,
            stratify=df['digit']
        )

        # Разделение train/val
        val_ratio = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val, test_size=val_ratio,
            random_state=self.config.RANDOM_STATE,
            stratify=train_val['digit']
        )

        return train, val, test

    def _split_stratified(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, ...]:
        """Стратифицированное разделение"""
        test_size = self.config.TEST_SIZE
        val_size = self.config.VAL_SIZE

        train, temp = train_test_split(
            df, test_size=test_size + val_size,
            random_state=self.config.RANDOM_STATE,
            stratify=df['digit']
        )

        val_ratio = test_size / (test_size + val_size)
        val, test = train_test_split(
            temp, test_size=val_ratio,
            random_state=self.config.RANDOM_STATE,
            stratify=temp['digit']
        )

        return train, val, test

    def _split_by_speakers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, ...]:
        """Разделение по дикторам"""
        test_size = self.config.TEST_SIZE
        val_size = self.config.VAL_SIZE

        # Уникальные дикторы
        speakers = df[['age', 'gender']].drop_duplicates()

        # Разделение дикторов
        train_sp, temp_sp = train_test_split(
            speakers, test_size=test_size + val_size,
            random_state=self.config.RANDOM_STATE
        )

        # Разделение оставшихся
        val_ratio = test_size / (test_size + val_size)
        if len(temp_sp) > 1:
            val_sp, test_sp = train_test_split(
                temp_sp, test_size=val_ratio,
                random_state=self.config.RANDOM_STATE
            )
        else:
            val_sp = test_sp = temp_sp

        # Фильтрация данных
        def filter_by_speakers(data, speakers_df):
            speaker_set = set(zip(speakers_df['age'], speakers_df['gender']))
            return data[
                data.apply(lambda x: (x['age'], x['gender']) in speaker_set, axis=1)
            ]

        return (
            filter_by_speakers(df, train_sp),
            filter_by_speakers(df, val_sp),
            filter_by_speakers(df, test_sp)
        )

    def print_split_info(self, splits: Dict[str, pd.DataFrame]):
        """Вывод информации о сплитах"""
        print("\n" + "=" * 60)
        print("📊 РАСПРЕДЕЛЕНИЕ ДАННЫХ ПО ВЫБОРКАМ")
        print("=" * 60)

        total = sum(len(df) for df in splits.values())

        for name, data in splits.items():
            pct = len(data) / total * 100 if total > 0 else 0
            print(f"\n   {name}:")
            print(f"      Записей: {len(data)} ({pct:.1f}%)")

            if len(data) > 0:
                digit_dist = data['digit'].value_counts().sort_index()
                print(f"      Классов: {len(digit_dist)}")
                print(f"      На класс: {digit_dist.min()}-{digit_dist.max()} записей")