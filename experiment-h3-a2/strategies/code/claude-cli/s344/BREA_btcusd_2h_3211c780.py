import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "ventana_tendencia": (20, 100, "int"),
    "donchian_salida": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, vol_mult, ventana_tendencia, donchian_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high = high.shift(1).rolling(donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(donchian_salida).min()
    vol_ma = volume.rolling(50).mean()
    trend_ma = close.rolling(ventana_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_ma50"] = vol_ma
    out["vol_ratio"] = volume / vol_ma
    out["trend_ma"] = trend_ma
    return out


def generate_signals(df, donchian_n, vol_mult, ventana_tendencia, donchian_salida, hold_max):
    ind = indicators(df, donchian_n, vol_mult, ventana_tendencia, donchian_salida, hold_max)
    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["donchian_high"]
    vol_ok = volume > (vol_mult * ind["vol_ma50"])
    trend_ok = close > ind["trend_ma"]

    entries = (breakout & vol_ok & trend_ok).fillna(False)

    exit_break = (close < ind["donchian_low_exit"]).fillna(False)

    # Salida por tiempo máximo en la posición: se cuentan barras desde la
    # última entrada, sin usar información futura.
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index)
    entry_idx = entry_idx.ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx
    exit_time = (bars_since_entry >= hold_max) & entry_idx.notna()

    exits = (exit_break | exit_time).fillna(False)

    return entries, exits