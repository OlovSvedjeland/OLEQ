import numpy as np
import librosa

def extract_mel_db(
        audio,
        sr,
        n_mels=128,
        n_fft=2048,
        hop_length=512
):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return mel_db.astype(np.float32)

def mel_to_nn_features(mel_db):
    mean = np.mean(mel_db, axis=1)
    std = np.std(mel_db, axis=1)

    return np.concatenate([
        mean,
        std
    ]).astype(np.float32)


def mel_to_cnn_features(mel_db):
    return mel_db[..., np.newaxis].astype(np.float32)

def extract_nn_features(
        audio,
        sr,
        n_mels=64,
        n_fft=2048,
        hop_length=512
):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    mean = np.mean(mel_db, axis=1)
    std = np.std(mel_db, axis=1)

    features = np.concatenate([
        mean,
        std
    ])

    return features.astype(np.float32)

def extract_cnn_features(
        audio,
        sr,
        n_mels=64,
        n_fft=2048,
        hop_length=512
):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return mel_db.astype(np.float32)


def extract_features_from_audio(audio, sr, n_mels):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=n_mels
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    mean = mel_db.mean(axis=1)
    std = mel_db.std(axis=1)

    features = np.concatenate([mean, std])

    return features, mean, std


def extract_features_from_path(path, n_mels=32):
    audio, sr = librosa.load(path, sr=None, mono=True)

    return extract_features_from_audio(
        audio,
        sr,
        n_mels=n_mels
    )