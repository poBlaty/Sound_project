"""
Модуль создания отчетов
"""
import os
import pandas as pd
from typing import Dict
from datetime import datetime
import json

from config import OutputConfig


class Reporter:
    """Класс для создания отчетов"""

    def __init__(self, config: OutputConfig):
        self.config = config
        os.makedirs(config.RESULTS_DIR, exist_ok=True)

    def save_metadata(self, df: pd.DataFrame):
        """Сохранение метаданных датасета"""
        if not self.config.SAVE_METADATA:
            return

        path = os.path.join(self.config.RESULTS_DIR, 'dataset_metadata.csv')
        df.to_csv(path, index=False)
        print(f"✓ Метаданные сохранены: {path}")

    def save_splits(self, splits: Dict[str, pd.DataFrame]):
        """Сохранение сплитов"""
        for name, data in splits.items():
            filename = f"{name.lower()}_data.csv"
            path = os.path.join(self.config.RESULTS_DIR, filename)
            data.to_csv(path, index=False)
            print(f"✓ {name}: {path}")

    def create_report(self, df: pd.DataFrame, splits: Dict[str, pd.DataFrame],
                      analysis_results: Dict):
        """Создание текстового отчета"""
        if not self.config.SAVE_REPORT:
            return

        report = self._generate_report(df, splits, analysis_results)
        path = os.path.join(self.config.RESULTS_DIR, 'analysis_report.txt')

        with open(path, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"✓ Отчет сохранен: {path}")

    def _generate_report(self, df: pd.DataFrame, splits: Dict[str, pd.DataFrame],
                         analysis: Dict) -> str:
        """Генерация текста отчета"""
        lines = []

        # Заголовок
        lines.append("=" * 60)
        lines.append("ОТЧЕТ ОБ АНАЛИЗЕ ДАТАСЕТА RUSSIAN SPEECH DIGITS")
        lines.append("=" * 60)
        lines.append(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        # Основная статистика
        lines.append("1. ОСНОВНАЯ СТАТИСТИКА")
        lines.append("-" * 40)
        stats = analysis.get('basic_stats', {})
        lines.append(f"Всего записей: {stats.get('total_records', 'N/A')}")
        lines.append(f"Размер: {stats.get('total_size_mb', 0):.2f} MB")
        lines.append(f"Средняя длительность: {stats.get('mean_duration', 0):.2f} сек")
        lines.append("")

        # Распределение
        lines.append("2. РАСПРЕДЕЛЕНИЕ ПО КЛАССАМ")
        lines.append("-" * 40)
        for digit, count in df['digit'].value_counts().sort_index().items():
            lines.append(f"Цифра {digit}: {count} ({count / len(df) * 100:.1f}%)")
        lines.append("")

        # Сплиты
        lines.append("3. РАЗДЕЛЕНИЕ ДАННЫХ")
        lines.append("-" * 40)
        total = sum(len(d) for d in splits.values())
        for name, data in splits.items():
            lines.append(f"{name}: {len(data)} ({len(data) / total * 100:.1f}%)")
        lines.append("")

        # Рекомендации
        lines.append("4. РЕКОМЕНДАЦИИ")
        lines.append("-" * 40)

        quality = analysis.get('quality_metrics', {})
        if quality.get('is_balanced', True):
            lines.append("✓ Классы сбалансированы")
        else:
            lines.append("⚠️ Рекомендуется балансировка классов")

        if len(df) < 500:
            lines.append("💡 Рекомендуется аугментация данных")

        lines.append("✓ Используйте MFCC признаки")
        lines.append("✓ Рекомендуемая архитектура: CNN или LSTM")

        return '\n'.join(lines)