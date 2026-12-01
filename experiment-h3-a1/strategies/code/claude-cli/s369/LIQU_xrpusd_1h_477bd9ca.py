import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_pct": (0.01, 0.06, "float"),
    "mult_vol": (1.3, 4.0, "float"),
    "lookback": (10, 60, "int"),
    "pos_rango": (0.2, 0.5, "float"),
}


def indicators(df, caida_pct, mult_vol, lookback, pos_rango):
    ret_barra = df["close"] / df["open"] - 1.0
    vol_media = df["volume"].rolling(lookback, min_periods=lookback).mean()
    vol_ratio = df["volume"] / vol_media
    rango = (df["high"] - df["low"]).replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango
    close_media = df["close"].rolling(lookback, min_periods=lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret_barra
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["pos_cierre"] = pos_cierre
    out["close_media"] = close_media
    return out


def generate_signals(df, caida_pct, mult_vol, lookback, pos_rango):
    ind = indicators(df, caida_pct, mult_vol, lookback, pos_rango)

    entries = (
        (ind["ret_barra"] < -caida_pct)
        & (ind["vol_ratio"] > mult_vol)
        & (ind["pos_cierre"] < pos_rango)
    ).fillna(False)

    exit_media = (df["close"] > ind["close_media"]).fillna(False)

    exits = exit_media

    return entries, exits