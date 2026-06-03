"""Тренер"""
from tensorflow import keras
import os

class Trainer:
    def __init__(self, config):
        self.config = config

    def _create_callbacks(self):
        return [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config.training.EARLY_STOP_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=self.config.training.REDUCE_LR_FACTOR,
                patience=self.config.training.REDUCE_LR_PATIENCE,
                min_lr=self.config.training.MIN_LR,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                os.path.join(self.config.model_dir, 'best_model.keras'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            keras.callbacks.CSVLogger(
                os.path.join(self.config.results_dir, 'training_log.csv')
            )
        ]

    def train(self, model, data):
        print("\n" + "="*60)
        print("🚀 ОБУЧЕНИЕ")
        print("="*60)
        print(f"  Эпохи: {self.config.training.EPOCHS}")
        print(f"  Batch: {self.config.training.BATCH_SIZE}")
        print(f"  LR: {self.config.training.LEARNING_RATE}")
        print("="*60)

        history = model.model.fit(
            data.train_gen,
            validation_data=data.val_gen,
            epochs=self.config.training.EPOCHS,
            callbacks=self._create_callbacks(),
            verbose=1
        )

        return history.history