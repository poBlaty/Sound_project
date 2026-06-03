"""Загрузка данных"""
import numpy as np
import pandas as pd
from tensorflow import keras

from audio_processor import AudioProcessor
from config import Config

class DataGenerator(keras.utils.Sequence):
    def __init__(self, df, processor, batch_size=32, shuffle=True, augment=False, **kwargs):

        super().__init__(**kwargs)

        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.n_mfcc = processor.config.N_MFCC
        self.time_steps = processor.config.MAX_TIME_STEPS
        self.indices = np.arange(len(df))
        self._on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.df) / self.batch_size))

    def __getitem__(self, idx):
        start = idx * self.batch_size
        end = min((idx + 1) * self.batch_size, len(self.df))
        batch_indices = self.indices[start:end]

        X = np.zeros((len(batch_indices), self.n_mfcc, self.time_steps, 1), dtype=np.float32)
        y = np.zeros((len(batch_indices), 10), dtype=np.float32)

        for i, df_idx in enumerate(batch_indices):
            row = self.df.iloc[df_idx]
            filepath = row['filepath']

            features = self.processor.process_file(filepath)
            if features is not None:
                X[i, :, :, 0] = features
                y[i, int(row['digit'])] = 1

        return X, y

    def _on_epoch_end(self):
        self.indices = np.arange(len(self.df))
        if self.shuffle:
            np.random.shuffle(self.indices)

    on_epoch_end = _on_epoch_end


class DataManager:
    def __init__(self, config: Config):
        self.config = config
        self.processor = AudioProcessor(config.audio)

        print("\n" + "="*60)
        print("📁 ЗАГРУЗКА ДАННЫХ")
        print("="*60)

        self.train_df = pd.read_csv(config.train_path)
        self.val_df = pd.read_csv(config.val_path)
        self.test_df = pd.read_csv(config.test_path)

        print(f"  Train: {len(self.train_df)} записей")
        print(f"  Val: {len(self.val_df)} записей")
        print(f"  Test: {len(self.test_df)} записей")

        self.train_gen = DataGenerator(self.train_df, self.processor,
                                       config.training.BATCH_SIZE, True, True)
        self.val_gen = DataGenerator(self.val_df, self.processor,
                                     config.training.BATCH_SIZE, False, False)
        self.test_gen = DataGenerator(self.test_df, self.processor,
                                      config.training.BATCH_SIZE, False, False)