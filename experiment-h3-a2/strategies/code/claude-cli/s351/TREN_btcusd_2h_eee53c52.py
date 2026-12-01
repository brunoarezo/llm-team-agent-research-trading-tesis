import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_entry": (10, 60, "int"),
    "donchian_exit": (5, 40, "int"),
    "trend_ma": (20, 100, "int"),
    "vol_mult": (0.8, 2.0, "float"),
}


def indicators(df, donchian_entry, donchian_exit, trend_ma, vol_mult):
    close = df["close"]
    volume = df["volume"]

    # Canal de entrada: máximo de las donchian_entry barras previas (excluye la actual)
    donchian_high = close.rolling(donchian_entry, min_periods=donchian_entry).max().shift(1)

    # Canal de salida: mínimo de las donchian_exit barras previas (excluye la actual)
    donchian_low = close.rolling(donchian_exit, min_periods=donchian_exit).min().shift(1)

    # Media móvil de tendencia
    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    # Filtro de participación por tics (volumen como proxy del conteo de tics)
    vol_short = volume.rolling(5, min_periods=5).mean()
    vol_long = volume.rolling(100, min_periods=100).mean()
    vol_ratio = vol_short / vol_long

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["trend_sma"] = trend_sma
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_ratio"] = vol_ratio
    out["vol_threshold"] = vol_mult
    return out


def generate_signals(df, donchian_entry, donchian_exit, trend_ma, vol_mult):
    ind = indicators(df, donchian_entry, donchian_exit, trend_ma, vol_mult)
    close = df["close"]

    valid_entry = ind["donchian_high"].notna() & ind["vol_ratio"].notna() & ind["trend_sma"].notna()
    valid_exit = ind["donchian_low"].notna() & ind["trend_sma"].notna()

    entries = (
        (close > ind["donchian_high"])
        & (ind["vol_ratio"] > vol_mult)
        & (close > ind["trend_sma"])
        & valid_entry
    )

    exits = (
        ((close < ind["donchian_low"]) | (close < ind["trend_sma"]))
        & valid_exit
    )

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits