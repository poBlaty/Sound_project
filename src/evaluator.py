"""Оценка модели"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os

class Evaluator:
    def __init__(self, class_names, results_dir):
        self.class_names = class_names
        self.results_dir = results_dir

    def plot_training_history(self, history):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        axes[0].plot(history['accuracy'], label='Train', linewidth=2)
        axes[0].plot(history['val_accuracy'], label='Val', linewidth=2)
        axes[0].set_title('Точность')
        axes[0].set_xlabel('Эпоха')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(history['loss'], label='Train', linewidth=2)
        axes[1].plot(history['val_loss'], label='Val', linewidth=2)
        axes[1].set_title('Потери')
        axes[1].set_xlabel('Эпоха')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.results_dir, 'training_history.png')
        plt.savefig(path, dpi=150)
        plt.show()
        print(f"✓ График: {path}")

    def evaluate(self, model, test_gen):
        print("\n" + "="*60)
        print("📊 ОЦЕНКА")
        print("="*60)

        test_loss, test_acc = model.model.evaluate(test_gen, verbose=1)
        print(f"\n✓ Точность: {test_acc:.2%}")

        # Предсказания
        all_preds, all_labels = [], []
        for i in range(len(test_gen)):
            X, y = test_gen[i]
            preds = model.model.predict(X, verbose=0)
            all_preds.extend(np.argmax(preds, axis=1))
            all_labels.extend(np.argmax(y, axis=1))

        # Отчёт
        print("\n📋 Отчёт по классам:")
        print(classification_report(all_labels, all_preds,
                                    target_names=self.class_names, digits=3))

        # Точность по классам
        print("\n📊 Точность по классам:")
        for i, name in enumerate(self.class_names):
            mask = np.array(all_labels) == i
            if mask.sum() > 0:
                acc = (np.array(all_preds)[mask] == i).mean()
                bar = "█" * int(acc * 20)
                print(f"  {name:7}: {acc:.2%} {bar}")

        # Матрица ошибок
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Матрица ошибок')
        plt.xlabel('Предсказано')
        plt.ylabel('Истина')
        plt.tight_layout()
        path = os.path.join(self.results_dir, 'confusion_matrix.png')
        plt.savefig(path, dpi=150)
        plt.show()
        print(f"✓ Матрица ошибок: {path}")

        return test_acc, test_loss