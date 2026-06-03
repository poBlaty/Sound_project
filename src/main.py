"""Главный файл - ЗАПУСК ОБУЧЕНИЯ"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from config import Config
from data_loader import DataManager
from model import DigitRecognizer
from trainer import Trainer
from evaluator import Evaluator

def main():
    print("\n" + "="*60)
    print("🎯 РАСПОЗНАВАНИЕ РУССКИХ ЦИФР")
    print("="*60)

    # Конфигурация
    config = Config()

    # Данные
    data = DataManager(config)

    # Модель
    print("\n🏗️ Модель...")
    model = DigitRecognizer(config.model.INPUT_SHAPE, config.model.NUM_CLASSES)
    model.build()
    model.compile(config.training.LEARNING_RATE)
    model.summary()

    # Обучение
    trainer = Trainer(config)
    history = trainer.train(model, data)

    # Оценка
    evaluator = Evaluator(config.class_names, config.results_dir)
    evaluator.plot_training_history(history)

    model.load(os.path.join(config.model_dir, 'best_model.keras'))
    test_acc, _ = evaluator.evaluate(model, data.test_gen)

    # Сохранение
    model_path = os.path.join(config.model_dir, 'digit_recognizer.keras')
    model.save(model_path)

    print("\n" + "="*60)
    print("✅ ГОТОВО!")
    print("="*60)
    print(f"  Точность: {test_acc:.2%}")
    print(f"  Модель: {model_path}")

if __name__ == "__main__":
    main()