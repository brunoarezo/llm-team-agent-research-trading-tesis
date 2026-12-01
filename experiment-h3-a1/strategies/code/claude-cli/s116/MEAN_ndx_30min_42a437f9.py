import numpy as np
import pandas as pd

PARAM_SPACE = {
    "accel_mult": (1.0, 3.0, "float"),   # cuánto más debe caer la 2a barra respecto a la 1a
    "range_mult": (1.0, 3.0, "float"),   # expansión de rango exigida vs. media previa
    "atr_n": (10, 60, "int"),            # ventana para rango medio y mediana de volumen previos
    "hold_bars": (2, 20, "int"),         # barras máximas en la posición
    "skip_bars": (1, 5, "int"),          # barras de 30min excluidas al inicio/fin de sesión
}


def _session_minutes(df):
    # Minuto del día de cada barra (asume índice datetime, hora local de mercado).
    return df.index.hour * 60 + df.index.minute


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, accel_mult, range_mult, atr_n, hold_bars, skip_bars):
    atr_n = int(atr_n)
    hold_bars = int(hold_bars)
    skip_bars = int(skip_bars)

    ret = (df["close"] - df["open"]) / df["open"]
    r1 = ret.shift(1)   # retorno de la barra anterior a la última cerrada
    r2 = ret            # retorno de la última barra cerrada

    tr = _true_range(df)
    avg_range_prior = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    vol_median_prior = df["volume"].rolling(atr_n, min_periods=atr_n).median().shift(1)

    minutes_of_day = pd.Series(_session_minutes(df), index=df.index)
    bar_interval = 30
    session_start_min = 9 * 60 + 30   # 09:30
    session_end_min = 16 * 60         # 16:00
    session_allowed = (
        (minutes_of_day >= session_start_min + skip_bars * bar_interval)
        & (minutes_of_day <= session_end_min - (skip_bars + 1) * bar_interval)
    ).astype(int)

    accel_gap = r2 - accel_mult * r1          # < 0 cuando r2 cae más que accel_mult * r1
    range_gap = tr - range_mult * avg_range_prior   # > 0 cuando hay expansión de rango
    volume_gap = df["volume"] - vol_median_prior     # > 0 cuando hay expansión de actividad

    out = pd.DataFrame(
        {
            "ret": ret,
            "r1": r1,
            "r2": r2,
            "true_range": tr,
            "avg_range_prior": avg_range_prior,
            "vol_median_prior": vol_median_prior,
            "minutes_of_day": minutes_of_day,
            "session_allowed": session_allowed,
            "accel_gap": accel_gap,
            "range_gap": range_gap,
            "volume_gap": volume_gap,
        },
        index=df.index,
    )
    return out


def generate_signals(df, accel_mult, range_mult, atr_n, hold_bars, skip_bars):
    hold_bars = int(hold_bars)

    ind = indicators(df, accel_mult, range_mult, atr_n, hold_bars, skip_bars)

    cond = (
        (ind["r2"] < 0)
        & (ind["r1"] < 0)
        & (ind["accel_gap"] < 0)
        & (ind["range_gap"] > 0)
        & (ind["volume_gap"] > 0)
        & (ind["session_allowed"] == 1)
        & ind["avg_range_prior"].notna()
        & ind["vol_median_prior"].notna()
        & ind["r1"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    closes = df["close"].values
    highs = df["high"].values
    cond_vals = cond.values

    in_position = False
    entry_high = None
    bars_in_trade = 0

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if closes[i] > entry_high or bars_in_trade >= hold_bars:
                exits.iat[i] = True
                in_position = False
                entry_high = None
                bars_in_trade = 0
            continue

        if cond_vals[i]:
            entries.iat[i] = True
            in_position = True
            entry_high = highs[i]
            bars_in_trade = 0

    return entries, exits