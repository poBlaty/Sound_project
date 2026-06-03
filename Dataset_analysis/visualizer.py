"""
Модуль визуализации результатов анализа
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, Dict
import os

from config import VisualizationConfig, AudioConfig
from audio_utils import AudioLoader


class DatasetVisualizer:
    """Визуализатор датасета"""

    def __init__(self, config: VisualizationConfig, audio_config: AudioConfig):
        self.config = config
        self.audio_config = audio_config
        self.audio_loader = AudioLoader(audio_config.SAMPLE_RATE)
        self._setup_style()

    def _setup_style(self):
        """Настройка стиля графиков"""
        plt.style.use('default')
        sns.set_palette("husl")

    def create_main_dashboard(self, df: pd.DataFrame, save_path: Optional[str] = None):
        """Создание главного дашборда с анализом"""
        fig = plt.figure(figsize=self.config.FIGURE_SIZE)
        fig.suptitle('АНАЛИЗ ДАТАСЕТА РУССКИХ ЦИФР',
                     fontsize=16, fontweight='bold', y=0.98)

        # Создание подграфиков
        self._plot_class_distribution(df, plt.subplot(2, 3, 1))
        self._plot_gender_pie(df, plt.subplot(2, 3, 2))
        self._plot_age_histogram(df, plt.subplot(2, 3, 3))
        self._plot_gender_digit_heatmap(df, plt.subplot(2, 3, 4))
        self._plot_duration_boxplot(df, plt.subplot(2, 3, 5))
        self._plot_duration_by_gender(df, plt.subplot(2, 3, 6))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.config.DPI, bbox_inches='tight')

        plt.show()

    def _plot_class_distribution(self, df: pd.DataFrame, ax):
        """Распределение по цифрам"""
        digit_counts = df['digit'].value_counts().sort_index()
        colors = plt.cm.viridis(np.linspace(0, 0.9, 10))
        bars = ax.bar(digit_counts.index, digit_counts.values,
                      color=colors, edgecolor='black', linewidth=0.5)

        ax.set_title('Распределение по цифрам', fontsize=12, fontweight='bold')
        ax.set_xlabel('Цифра')
        ax.set_ylabel('Количество записей')
        ax.set_xticks(range(10))
        ax.grid(axis='y', alpha=0.3)

        for bar, val in zip(bars, digit_counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(digit_counts.values) * 0.01,
                    str(val), ha='center', fontsize=9)

    def _plot_gender_pie(self, df: pd.DataFrame, ax):
        """Круговая диаграмма по полу"""
        gender_counts = df['gender'].value_counts()
        colors = [self.config.GENDER_COLORS.get(g, '#95A5A6')
                  for g in gender_counts.index]

        wedges, texts, autotexts = ax.pie(
            gender_counts.values,
            labels=gender_counts.index,
            autopct='%1.1f%%',
            colors=colors,
            startangle=90,
            explode=[0.05] * len(gender_counts)
        )

        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        ax.set_title('Распределение по полу', fontsize=12, fontweight='bold')

    def _plot_age_histogram(self, df: pd.DataFrame, ax):
        """Гистограмма возраста"""
        n_bins = min(20, len(df['age'].unique()))
        ax.hist(df['age'], bins=n_bins, color='#45B7D1',
                edgecolor='black', alpha=0.7)

        ax.axvline(df['age'].mean(), color='red', linestyle='--',
                   linewidth=2, label=f'Средний: {df["age"].mean():.1f}')
        ax.axvline(df['age'].median(), color='green', linestyle='--',
                   linewidth=2, label=f'Медиана: {df["age"].median():.0f}')

        ax.set_title('Распределение по возрасту', fontsize=12, fontweight='bold')
        ax.set_xlabel('Возраст (лет)')
        ax.set_ylabel('Количество записей')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

    def _plot_gender_digit_heatmap(self, df: pd.DataFrame, ax):
        """Тепловая карта: цифры × пол"""
        pivot = df.pivot_table(
            index='digit', columns='gender',
            aggfunc='size', fill_value=0
        )

        sns.heatmap(pivot, annot=True, fmt='d', cmap=self.config.COLORMAP,
                    ax=ax, cbar_kws={'label': 'Количество записей'},
                    linewidths=0.5, linecolor='gray')

        ax.set_title('Цифры × Пол', fontsize=12, fontweight='bold')
        ax.set_xlabel('Пол')
        ax.set_ylabel('Цифра')

    def _plot_duration_boxplot(self, df: pd.DataFrame, ax):
        """Boxplot длительности по цифрам"""
        df.boxplot(column='duration', by='digit', ax=ax, grid=True,
                   patch_artist=True,
                   boxprops=dict(facecolor='#95E1D3', alpha=0.7),
                   medianprops=dict(color='red', linewidth=2))

        ax.set_title('Длительность по цифрам', fontsize=12, fontweight='bold')
        ax.set_xlabel('Цифра')
        ax.set_ylabel('Длительность (сек)')
        ax.get_figure().suptitle('')
        ax.grid(axis='y', alpha=0.3)

    def _plot_duration_by_gender(self, df: pd.DataFrame, ax):
        """Средняя длительность по полу"""
        for gender in df['gender'].unique():
            gender_data = df[df['gender'] == gender].groupby('digit')['duration'].mean()
            ax.plot(gender_data.index, gender_data.values, 'o-',
                    color=self.config.GENDER_COLORS.get(gender, 'gray'),
                    label=gender, linewidth=2, markersize=8)

        ax.set_title('Средняя длительность по полу', fontsize=12, fontweight='bold')
        ax.set_xlabel('Цифра')
        ax.set_ylabel('Средняя длительность (сек)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(10))

    def create_splits_visualization(self, splits: Dict[str, pd.DataFrame],
                                    save_path: Optional[str] = None):
        """Визуализация сплитов"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('РАСПРЕДЕЛЕНИЕ ЦИФР ПО ВЫБОРКАМ',
                     fontsize=14, fontweight='bold')

        for ax, (name, data) in zip(axes, splits.items()):
            self._plot_split_distribution(ax, name, data)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.config.DPI, bbox_inches='tight')

        plt.show()

    def _plot_split_distribution(self, ax, name: str, data: pd.DataFrame):
        """Распределение цифр в одном сплите"""
        if len(data) == 0:
            ax.text(0.5, 0.5, 'Нет данных', ha='center', va='center',
                    transform=ax.transAxes, fontsize=14)
            ax.set_title(f'{name}\n(пусто)', fontsize=12)
            return

        digit_counts = data['digit'].value_counts()
        all_digits = pd.Series(0, index=range(10))
        all_digits.update(digit_counts)

        colors = plt.cm.Set3(np.linspace(0, 1, 10))
        bars = ax.bar(all_digits.index, all_digits.values,
                      color=colors, edgecolor='black', linewidth=0.5)

        ax.set_title(f'{name}\n({len(data)} записей)',
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('Цифра')
        ax.set_ylabel('Количество')
        ax.set_xticks(range(10))
        ax.grid(axis='y', alpha=0.3)

        for bar, val in zip(bars, all_digits.values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(all_digits.values) * 0.02,
                        str(int(val)), ha='center', fontsize=8)