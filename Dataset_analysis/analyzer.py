"""
Анализатор датасета
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class DatasetAnalyzer:
    """Анализатор датасета"""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self._cache: Dict[str, Any] = {}

    def full_analysis(self) -> Dict[str, Any]:
        """Полный анализ датасета"""
        return {
            'basic_stats': self.basic_statistics(),
            'class_distribution': self.class_distribution(),
            'gender_distribution': self.gender_distribution(),
            'age_statistics': self.age_statistics(),
            'speaker_info': self.speaker_info(),
            'quality_metrics': self.quality_metrics()
        }

    def basic_statistics(self) -> Dict[str, Any]:
        """Основная статистика"""
        if 'basic_stats' in self._cache:
            return self._cache['basic_stats']

        stats = {
            'total_records': len(self.df),
            'total_size_mb': self.df['size_kb'].sum() / 1024,
            'mean_duration': self.df['duration'].mean(),
            'std_duration': self.df['duration'].std(),
            'min_duration': self.df['duration'].min(),
            'max_duration': self.df['duration'].max(),
            'median_duration': self.df['duration'].median()
        }

        self._cache['basic_stats'] = stats
        return stats

    def class_distribution(self) -> pd.Series:
        """Распределение по классам (цифрам)"""
        return self.df['digit'].value_counts().sort_index()

    def gender_distribution(self) -> pd.Series:
        """Распределение по полу"""
        return self.df['gender'].value_counts()

    def age_statistics(self) -> Dict[str, float]:
        """Статистика по возрасту"""
        return {
            'mean': self.df['age'].mean(),
            'median': self.df['age'].median(),
            'std': self.df['age'].std(),
            'min': self.df['age'].min(),
            'max': self.df['age'].max()
        }

    def speaker_info(self) -> Dict[str, Any]:
        """Информация о дикторах"""
        speakers = self.df.groupby(['age', 'gender'])
        return {
            'total_speakers': speakers.ngroups,
            'avg_recordings_per_speaker': speakers.size().mean(),
            'speakers_by_gender': self.df.groupby('gender')['age'].nunique().to_dict()
        }

    def quality_metrics(self) -> Dict[str, Any]:
        """Метрики качества датасета"""
        class_dist = self.class_distribution()
        imbalance_ratio = class_dist.max() / class_dist.min() if class_dist.min() > 0 else float('inf')

        return {
            'class_balance_ratio': imbalance_ratio,
            'is_balanced': imbalance_ratio <= 1.5,
            'duration_outliers': len(self._get_duration_outliers()),
            'sample_rate_distribution': self.df[
                'sample_rate'].value_counts().to_dict() if 'sample_rate' in self.df.columns else {}
        }

    def _get_duration_outliers(self, min_dur: float = 0.3, max_dur: float = 3.0) -> pd.DataFrame:
        """Поиск выбросов по длительности"""
        return self.df[
            (self.df['duration'] < min_dur) |
            (self.df['duration'] > max_dur)
            ]

    def print_report(self):
        """Вывод отчета в консоль"""
        stats = self.basic_statistics()

        print("\n" + "=" * 60)
        print("📊 СТАТИСТИЧЕСКИЙ АНАЛИЗ ДАТАСЕТА")
        print("=" * 60)

        print(f"\n✅ ОСНОВНАЯ ИНФОРМАЦИЯ:")
        print(f"   Записей: {stats['total_records']}")
        print(f"   Размер: {stats['total_size_mb']:.2f} MB")
        print(f"   Средняя длительность: {stats['mean_duration']:.2f} ± {stats['std_duration']:.2f} сек")

        print(f"\n🔢 РАСПРЕДЕЛЕНИЕ ПО ЦИФРАМ:")
        class_dist = self.class_distribution()
        max_count = class_dist.max()
        for digit, count in class_dist.items():
            bar = "█" * int(count / max_count * 20)
            print(f"   {digit}: {count:4d} {bar}")

        quality = self.quality_metrics()
        print(f"\n⚖️ БАЛАНС: {quality['class_balance_ratio']:.2f}x",
              "✓" if quality['is_balanced'] else "⚠️")