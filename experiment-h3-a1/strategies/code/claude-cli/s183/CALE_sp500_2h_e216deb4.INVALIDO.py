import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "ret_n": (5, 40, "int"),
    "umbral_caida": (0.02, 0.15, "float"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, ma_n, ret_n, umbral_caida, hold_bars):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    ret_acum = close.pct_change(ret_n)

    dow = df.index.dayofweek
    hour = df.index.hour

    is_tuesday_first_bar = pd.Series(
        (dow == 1), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_acum"] = ret_acum
    out["close_vs_ma"] = close - ma
    out["dow"] = dow
    out["hour"] = hour
    out["is_tuesday"] = is_tuesday_first_bar.astype(float)
    out["umbral_caida_neg"] = -umbral_caida
    return out


def generate_signals(df, ma_n, ret_n, umbral_caida, hold_bars):
    close = df["close"]
    n = len(df)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    ret_acum = close.pct_change(ret_n)

    dow = df.index.to_series().dt.dayofweek
    dow_shift = dow.shift(1)

    # primera barra de la sesion del martes: dia actual = martes,
    # dia de la barra anterior != martes (o NaN al inicio de la serie)
    is_first_tuesday_bar = (dow == 1) & (dow_shift != 1)

    no_caida_extrema = ret_acum > (-umbral_caida)
    sobre_media = close > ma

    entries = is_first_tuesday_bar & no_caida_extrema & sobre_media
    entries = entries.fillna(False)

    # salida por tiempo: hold_bars barras despues de cada entrada
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits