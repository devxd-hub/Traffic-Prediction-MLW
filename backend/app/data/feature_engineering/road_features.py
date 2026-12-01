
import pandas as pd
import numpy as np

def create_road_features(df):

    # Road category
    df["road_type"] = df["road_type"].str.lower()

    # Highway indicator
    df["is_highway"] = (
        df["road_type"].isin(
            ["motorway", "trunk", "highway"]
        )
    ).astype(int)

    # Major road indicator
    df["is_major_road"] = (
        df["road_type"].isin(
            ["motorway", "trunk", "primary"]
        )
    ).astype(int)

    # Road length category
    df["road_length_category"] = pd.cut(
        df["road_length"],
        bins=[0, 1, 5, 10, np.inf],
        labels=["Short", "Medium", "Long", "Very Long"]
    )

    # Speed category
    df["speed_category"] = pd.cut(
        df["speed_limit"],
        bins=[0, 30, 60, 100, np.inf],
        labels=["Low", "Medium", "High", "Very High"]
    )

    # Number of lanes category
    df["wide_road"] = (
        df["num_lanes"] >= 4
    ).astype(int)

    # Intersection proximity
    df["near_intersection"] = (
        df["intersection_distance"] <= 100
    ).astype(int)

    return df