"""Обработка аудио"""
import numpy as np
import librosa

class AudioProcessor:
    def __init__(self, config):
        self.config = config

    def load_audio(self, filepath):
        try:
            audio, sr = librosa.load(filepath, sr=self.config.SAMPLE_RATE, mono=True)
            target = self.config.TARGET_LENGTH
            if len(audio) > target:
                return audio[:target]
            return np.pad(audio, (0, target - len(audio)))
        except:
            return None

    def extract_mfcc(self, audio):
        mfcc = librosa.feature.mfcc(
            y=audio, sr=self.config.SAMPLE_RATE,
            n_mfcc=self.config.N_MFCC,
            n_fft=self.config.N_FFT,
            hop_length=self.config.HOP_LENGTH
        )
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)

        if mfcc.shape[1] < self.config.MAX_TIME_STEPS:
            pad = self.config.MAX_TIME_STEPS - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad)))
        else:
            mfcc = mfcc[:, :self.config.MAX_TIME_STEPS]

        return mfcc

    def process_file(self, filepath):
        audio = self.load_audio(filepath)
        if audio is None:
            return None
        return self.extract_mfcc(audio)

    def augment(self, audio):
        augmented = [audio]
        noise = np.random.normal(0, 0.005, len(audio))
        augmented.append(audio + noise)
        return augmented