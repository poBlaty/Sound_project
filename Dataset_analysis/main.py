"""
Главный скрипт анализа датасета русских цифр
"""
import logging
import sys
from typing import Optional

import pandas as pd

from config import Config
from audio_utils import AudioLoader, FilenameParser
from dataset_loader import DatasetLoader
from analyzer import DatasetAnalyzer
from visualizer import DatasetVisualizer
from splitter import DatasetSplitter
from reporter import Reporter

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('dataset_analysis.log', encoding='utf-8')
    ]
)

logger = logging.getLogger(__name__)


class DatasetPipeline:
    """Основной пайплайн анализа датасета"""

    def __init__(self, config: Config):
        self.config = config
        self.loader = DatasetLoader(config.dataset)
        self.splitter = DatasetSplitter(config.split)
        self.visualizer = DatasetVisualizer(config.viz, config.audio)
        self.reporter = Reporter(config.output)

        self.df: Optional[pd.DataFrame] = None
        self.splits: Optional[dict] = None
        self.analysis_results: Optional[dict] = None

    def run(self):
        """Запуск полного пайплайна"""
        logger.info("=" * 60)
        logger.info("🚀 ЗАПУСК АНАЛИЗА ДАТАСЕТА")
        logger.info("=" * 60)

        try:
            # 1. Загрузка
            self._step_load()
            if self.df is None:
                return

            # 2. Анализ
            self._step_analyze()

            # 3. Визуализация
            self._step_visualize()

            # 4. Разделение
            self._step_split()

            # 5. Сохранение
            self._step_save()

            logger.info("\n✅ АНАЛИЗ УСПЕШНО ЗАВЕРШЕН!")
            self._print_summary()

        except Exception as e:
            logger.error(f"❌ Ошибка: {e}", exc_info=True)

    def _step_load(self):
        """Шаг 1: Загрузка датасета"""
        logger.info("\n📁 ЗАГРУЗКА ДАТАСЕТА...")
        self.df = self.loader.load()

        if self.df is not None:
            logger.info(f"✓ Загружено {len(self.df)} записей")
        else:
            logger.error("Не удалось загрузить датасет")

    def _step_analyze(self):
        """Шаг 2: Анализ"""
        logger.info("\n📊 АНАЛИЗ ДАТАСЕТА...")
        analyzer = DatasetAnalyzer(self.df)
        self.analysis_results = analyzer.full_analysis()
        analyzer.print_report()

    def _step_visualize(self):
        """Шаг 3: Визуализация"""
        logger.info("\n📈 СОЗДАНИЕ ВИЗУАЛИЗАЦИЙ...")

        if self.config.output.SAVE_PLOTS:
            import os
            os.makedirs(self.config.output.RESULTS_DIR, exist_ok=True)
            save_path = os.path.join(self.config.output.RESULTS_DIR, 'dataset_analysis.png')
        else:
            save_path = None

        self.visualizer.create_main_dashboard(self.df, save_path)

    def _step_split(self):
        """Шаг 4: Разделение на выборки"""
        logger.info("\n✂️ РАЗДЕЛЕНИЕ ДАННЫХ...")
        self.splits = self.splitter.split(self.df)
        self.splitter.print_split_info(self.splits)

        # Визуализация сплитов
        if self.config.output.SAVE_PLOTS:
            import os
            save_path = os.path.join(self.config.output.RESULTS_DIR, 'data_splits.png')
        else:
            save_path = None

        self.visualizer.create_splits_visualization(self.splits, save_path)

    def _step_save(self):
        """Шаг 5: Сохранение результатов"""
        logger.info("\n💾 СОХРАНЕНИЕ РЕЗУЛЬТАТОВ...")

        self.reporter.save_metadata(self.df)
        self.reporter.save_splits(self.splits)
        self.reporter.create_report(self.df, self.splits, self.analysis_results)

    def _print_summary(self):
        """Вывод итоговой информации"""
        print("\n" + "=" * 60)
        print("📁 СОЗДАННЫЕ ФАЙЛЫ:")
        print("=" * 60)

        import os
        results_dir = self.config.output.RESULTS_DIR

        if os.path.exists(results_dir):
            for file in os.listdir(results_dir):
                filepath = os.path.join(results_dir, file)
                size = os.path.getsize(filepath) / 1024
                print(f"   📄 {file} ({size:.1f} KB)")


def main():
    """Точка входа"""
    # Инициализация конфигурации
    config = Config()

    # Можно изменить путь к датасету
    # config.update_path("путь/к/вашему/датасету")

    # Настройка отображения pandas
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)
    pd.set_option('display.max_colwidth', 50)

    # Запуск пайплайна
    pipeline = DatasetPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()