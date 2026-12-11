import os
import numpy as np
import librosa
from pathlib import Path
import load_metadata as lm

import audio_features as af
import tensorflow as tf

DEFAULT_EQ_FREQS = np.array([
    40, 80, 220, 500,
    1600, 4000, 8000, 16000
])

AUDIO_EXTENSIONS = (
    ".mp3",
    ".wav",
    ".flac",
    ".m4a"
)

TARGET_SR = 44_100

KNOWN_BAD_FMA_IDS = {
    "099134",
    "108925",
    "133297"
}

def match_rms(audio, reference_audio):
    audio_rms = np.sqrt(np.mean(audio ** 2))
    reference_rms = np.sqrt(np.mean(reference_audio ** 2))

    if audio_rms == 0:
        return audio

    return audio * (reference_rms / audio_rms)

def db_to_amplitude(db):
    return 10 ** (db / 20)

def find_audio_files(audio_folder):
    audio_folder = Path(audio_folder)

    if not audio_folder.is_dir():
        raise ValueError(
            f"Folder does not exist: {audio_folder.resolve()}"
        )

    audio_files = sorted(
        path
        for path in audio_folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in AUDIO_EXTENSIONS
    )

    if not audio_files:
        raise ValueError(
            f"No audio files found in: {audio_folder.resolve()}"
        )

    return audio_files

def split_into_chunks(
        audio,
        sr,
        chunk_duration_sec=4,
        max_duration_sec=None
):
    chunk_samples = int(round(chunk_duration_sec * sr))

    if max_duration_sec is not None:
        max_samples = int(max_duration_sec * sr)
        audio = audio[:max_samples]

    chunks = []

    for start in range(
            0,
            len(audio) - chunk_samples + 1,
            chunk_samples
    ):
        end = start + chunk_samples
        chunk = audio[start:end]
        chunks.append(chunk)

    return chunks

def load_audio_chunks(
        audio_path,
        chunk_duration_sec,
        max_duration_sec
):
    try:
        clean_audio, sr = librosa.load(
            audio_path,
            sr=TARGET_SR,
            mono=True
        )

    except Exception as error:
        print(
            f"\nSkipping unreadable file: {audio_path}\n"
            f"Reason: {type(error).__name__}: {error}"
        )

        return None, None

    if (
        clean_audio.size == 0
        or not np.all(np.isfinite(clean_audio))
    ):
        print(
            f"\nSkipping invalid audio: {audio_path}"
        )

        return None, None

    chunks = split_into_chunks(
        clean_audio,
        sr,
        chunk_duration_sec=chunk_duration_sec,
        max_duration_sec=max_duration_sec
    )

    return chunks, sr



def create_examples_from_chunk(
        chunk,
        sr,
        n_versions,
        n_mels,
        eq_freqs
):
    X_nn_chunk = []
    X_cnn_chunk = []
    y_chunk = []

    for _ in range(n_versions):
        degraded_audio, target_eq = apply_random_eq(
            audio=chunk,
            sr=sr,
            eq_freqs=eq_freqs
        )

        mel_db = af.extract_mel_db(
            degraded_audio,
            sr,
            n_mels=n_mels
        )

        nn_features = af.mel_to_nn_features(mel_db)
        cnn_features = af.mel_to_cnn_features(mel_db)

        X_nn_chunk.append(nn_features)
        X_cnn_chunk.append(cnn_features)
        y_chunk.append(target_eq)

    return (
        X_nn_chunk,
        X_cnn_chunk,
        y_chunk
    )

def create_random_eq_curve(n_bands, max_db=15.0):
    curve = np.random.uniform(
        -max_db,
        max_db,
        size=n_bands
    )

    curve -= np.mean(curve)

    max_abs = np.max(np.abs(curve))

    if max_abs > max_db:
        curve *= max_db / max_abs

    return curve.astype(np.float32)

def apply_random_eq(audio, sr, eq_freqs):
    eq_freqs = np.asarray(eq_freqs, dtype=np.float32)

    applied_eq_db = create_random_eq_curve(
        n_bands=len(eq_freqs),
        max_db=15.0
    )

    n_fft = 4096
    hop_length = 1024

    D = librosa.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length
    )

    freqs = librosa.fft_frequencies(
        sr=sr,
        n_fft=n_fft
    )

    gain_curve_db = np.interp(
        freqs,
        eq_freqs,
        applied_eq_db,
        left=applied_eq_db[0],
        right=applied_eq_db[-1]
    )

    gain_curve_amp = db_to_amplitude(gain_curve_db)

    D_eq = D * gain_curve_amp[:, np.newaxis]

    degraded_audio = librosa.istft(
        D_eq,
        hop_length=hop_length,
        length=len(audio)
    )

    degraded_audio = match_rms(
        degraded_audio,
        audio
    )

    peak = np.max(np.abs(degraded_audio))

    if peak > 0.99:
        degraded_audio = degraded_audio / peak * 0.99

    target_correction_db = -applied_eq_db

    return degraded_audio, target_correction_db


def build_dataset_from_folder(
        clean_folder,
        eq_freqs=None,
        n_mels=64,
        songs=None,
        n_versions_per_chunk=20,
        chunk_duration_sec=4,
        max_duration_sec=None,
        max_chunks_per_song=None
):
    if eq_freqs is None:
        eq_freqs = DEFAULT_EQ_FREQS

    eq_freqs = np.asarray(
        eq_freqs,
        dtype=np.float32
    )

    genre_onehot = lm.one_hot()

    audio_files = find_audio_files(clean_folder)

    audio_files = [
        audio_file
        for audio_file in audio_files
        if audio_file.stem not in KNOWN_BAD_FMA_IDS
    ]

    rng = np.random.default_rng(42)
    rng.shuffle(audio_files)

    if songs is not None:
        if songs <= 0:
            raise ValueError(
                f"songs måste vara större än 0, fick {songs}"
            )

        audio_files = audio_files[:songs]

    print(
        f"Using {len(audio_files)} songs."
    )

    X_nn = []
    X_cnn = []
    y = []
    song_ids = []
    genre_inputs = []

    for song_index, audio_file in enumerate(audio_files):

        track_id = int(audio_file.stem)

        genre_vector = genre_onehot.loc[track_id].to_numpy(
            dtype=np.float32
        )

        audio_path = audio_file

        print(
            f"\nLoading song {song_index + 1}/"
            f"{len(audio_files)}: {audio_file}"
        )

        chunks, sr = load_audio_chunks(
            audio_path=audio_path,
            chunk_duration_sec=chunk_duration_sec,
            max_duration_sec=max_duration_sec
        )

        if chunks is None:
            continue

        if not chunks:
            print(
                f"Skipping file without complete chunks: "
                f"{audio_file}"
            )
            continue

        total_chunks = len(chunks)

        if (
            max_chunks_per_song is not None
            and total_chunks > max_chunks_per_song
        ):
            selected_indices = np.linspace(
                0,
                total_chunks - 1,
                num=max_chunks_per_song,
                dtype=int
            )

            chunks = [
                chunks[index]
                for index in selected_indices
            ]

        print(
            f"Using {len(chunks)}/"
            f"{total_chunks} chunks."
        )

        for chunk_index, chunk in enumerate(chunks):
            (
                X_nn_chunk,
                X_cnn_chunk,
                y_chunk
            ) = create_examples_from_chunk(
                chunk=chunk,
                sr=sr,
                n_versions=n_versions_per_chunk,
                n_mels=n_mels,
                eq_freqs=eq_freqs
            )

            X_nn.extend(X_nn_chunk)
            X_cnn.extend(X_cnn_chunk)
            y.extend(y_chunk)

            song_ids.extend(
                [song_index] * len(y_chunk)
            )
            genre_inputs.extend(
                [genre_vector] * len(y_chunk)
            )

            print(
                f"Finished chunk "
                f"{chunk_index + 1}/{len(chunks)}"
            )

    if not y:
        raise ValueError(
            "Dataset is empty. "
            "No training examples were created."
        )

    assert (
            len(X_nn)
            == len(X_cnn)
            == len(y)
            == len(song_ids)
            == len(genre_inputs)
    )

    shape_counts = {}

    for example in X_cnn:
        shape = np.asarray(example).shape
        shape_counts[shape] = shape_counts.get(shape, 0) + 1

    print("\nCNN shape counts:")

    for shape, count in shape_counts.items():
        print(f"{shape}: {count}")

    return (
        np.asarray(X_nn, dtype=np.float32),
        np.asarray(X_cnn, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(song_ids, dtype=np.int32),
        np.asarray(genre_inputs, dtype=np.float32)
    )

def eq_loss(y_true, y_pred):
    mse = tf.reduce_mean(
        tf.square(y_true - y_pred)
    )

    true_centered = y_true - tf.reduce_mean(
        y_true,
        axis=0,
        keepdims=True
    )

    pred_centered = y_pred - tf.reduce_mean(
        y_pred,
        axis=0,
        keepdims=True
    )

    covariance = tf.reduce_mean(
        true_centered * pred_centered,
        axis=0
    )

    true_std = tf.math.reduce_std(
        y_true,
        axis=0
    )

    pred_std = tf.math.reduce_std(
        y_pred,
        axis=0
    )

    correlation = covariance / (
        true_std * pred_std + 1e-6
    )

    correlation_loss = (
        1.0 - tf.reduce_mean(correlation)
    )

    variance_loss = tf.reduce_mean(
        tf.square(true_std - pred_std)
    )

    return (
        mse
        + 2.0 * correlation_loss
        + 0.25 * variance_loss
    )