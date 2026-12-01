import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "entrada_z": (1.2, 3.2, "float"),
    "atr_win": (6, 35, "int"),
    "expansion_min": (1.0, 2.2, "float"),
    "hold_max": (8, 70, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, ventana, entrada_z, atr_win, expansion_min, hold_max):
    close = df["close"]
    volume = df["volume"]

    media = close.rolling(ventana, min_periods=ventana).mean()
    desv = close.rolling(ventana, min_periods=ventana).std()
    ext = (close - media) / desv.replace(0, np.nan)

    tr = _true_range(df)
    atr = tr.rolling(atr_win, min_periods=atr_win).mean()
    atr_ref = tr.rolling(5 * atr_win, min_periods=5 * atr_win).mean()
    expansion = atr / atr_ref.replace(0, np.nan)

    # Filtro de agotamiento de actividad (parámetros fijos, no libres):
    # ventana corta de actividad y umbral de caída respecto al pico reciente.
    act_corto = 5
    act_decay = 0.85

    act = volume.rolling(act_corto, min_periods=act_corto).mean() / (
        volume.rolling(5 * act_corto, min_periods=5 * act_corto).mean().replace(0, np.nan)
    )
    act_peak = act.rolling(act_corto, min_periods=act_corto).max()
    act_ratio_vs_peak = act / act_peak.replace(0, np.nan)

    out = pd.DataFrame({
        "media": media,
        "desv": desv,
        "ext": ext,
        "atr": atr,
        "atr_ref": atr_ref,
        "expansion": expansion,
        "act": act,
        "act_peak": act_peak,
        "act_ratio_vs_peak": act_ratio_vs_peak,
    }, index=df.index)
    return out


def generate_signals(df, ventana, entrada_z, atr_win, expansion_min, hold_max):
    ind = indicators(df, ventana, entrada_z, atr_win, expansion_min, hold_max)
    close = df["close"]

    act_decay = 0.85  # mismo valor fijo usado en indicators

    raw_long = (
        (ind["ext"] < -entrada_z)
        & (ind["expansion"] > expansion_min)
        & (ind["act_ratio_vs_peak"] < act_decay)
    ).fillna(False)

    reversion_completa = (close >= ind["media"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    raw_long_vals = raw_long.values
    reversion_vals = reversion_completa.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if raw_long_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if reversion_vals[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits