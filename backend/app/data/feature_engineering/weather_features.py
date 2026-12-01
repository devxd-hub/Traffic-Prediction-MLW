
import pandas as pd
import numpy as np

def create_weather_features(df):

    # Rain indicator
    df["is_raining"] = (
        df["rainfall"] > 0
    ).astype(int)

    # Heavy rainfall indicator
    df["heavy_rain"] = (
        df["rainfall"] >= 10
    ).astype(int)

    # Low visibility indicator
    df["low_visibility"] = (
        df["visibility"] < 2
    ).astype(int)

    # High humidity indicator
    df["high_humidity"] = (
        df["humidity"] >= 80
    ).astype(int)

    # High wind indicator
    df["high_wind"] = (
        df["wind_speed"] >= 30
    ).astype(int)

    # Combined weather indicator
    df["weather_severity"] = (
        df["heavy_rain"] +
        df["low_visibility"] +
        df["high_wind"]
    )

    # Temperature category
    df["temperature_category"] = pd.cut(
        df["temperature"],
        bins=[-np.inf, 15, 25, 35, np.inf],
        labels=["Cold", "Moderate", "Warm", "Hot"]
    )

    return df