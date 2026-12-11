import pandas as pd

raw_tracks = pd.read_csv("fma_metadata/raw_tracks.csv")


def get_genres():
    raw_tracks["genre"] = raw_tracks["track_genres"].str.extract(
        r"'genre_title': '([^']+)'"
    )
    return raw_tracks["genre"]

def one_hot():

    genres = get_genres()
    genre_onehot = pd.get_dummies(
        genres,
        dtype="float32"
    )
    genre_onehot.index = raw_tracks["track_id"]

    return genre_onehot

def get_genre_id():
    raw_tracks["genre_id"] = raw_tracks["track_genres"].str.extract(
        r"'genre_id': '(\d+)'"
    )

    return raw_tracks["genre_id"]

