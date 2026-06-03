"""Модуль для предсказаний"""
import numpy as np
import tensorflow as tf
from audio_processor import AudioProcessor
from config import AudioConfig, DataConfig


class DigitPredictor:
    def __init__(self, model_path: str = 'models/best_model.keras'):
        self.processor = AudioProcessor(AudioConfig())
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = [
            'ноль', 'один', 'два', 'три', 'четыре',
            'пять', 'шесть', 'семь', 'восемь', 'девять'
        ]

    def predict_file(self, filepath: str) -> dict:
        features = self.processor.process_file(filepath)
        if features is None:
            return None

        features = features.reshape(1, *features.shape, 1)
        predictions = self.model.predict(features, verbose=0)
        digit = np.argmax(predictions)

        return {
            'digit': int(digit),
            'name': self.class_names[digit],
            'confidence': float(predictions[0][digit]),
            'probabilities': predictions[0].tolist()
        }

    def predict_microphone(self, duration: float = 2.0) -> dict:
        import sounddevice as sd
        import soundfile as sf
        import tempfile

        print(f"🎤 Говорите цифру ({duration} сек)...")
        audio = sd.rec(
            int(duration * 16000),
            samplerate=16000,
            channels=1
        )
        sd.wait()

        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            sf.write(f.name, audio, 16000)
            result = self.predict_file(f.name)

        return result

    def print_result(self, result: dict):
        if result:
            print(f"\n✅ Распознано: {result['name']}")
            print(f"   Уверенность: {result['confidence']:.2%}")
        else:
            print("❌ Не удалось распознать")