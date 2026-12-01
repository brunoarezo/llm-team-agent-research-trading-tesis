import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_len": (10, 50, "int"),      # nº de barras de la ventana de compresión/canal
    "pct_thr": (10.0, 35.0, "float"),    # percentil inferior (sobre 250 obs) que define "compresión"
    "exit_len": (5, 40, "int"),          # longitud de la media móvil de salida
    "hold_max": (10, 80, "int"),         # nº máximo de barras en la posición
}


def indicators(df, squeeze_len, pct_thr, exit_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de compresión: rango (máximo-mínimo) de las últimas squeeze_len barras
    # (incluye la barra actual, solo usa información pasada y presente).
    roll_high_incl = high.rolling(squeeze_len, min_periods=squeeze_len).max()
    roll_low_incl = low.rolling(squeeze_len, min_periods=squeeze_len).min()
    range_norm = (roll_high_incl - roll_low_incl) / close

    # Umbral de compresión: percentil inferior pct_thr del rango normalizado
    # sobre las últimas 250 observaciones (ventana móvil causal).
    q = max(0.0, min(1.0, pct_thr / 100.0))
    win = 250
    threshold = range_norm.rolling(win, min_periods=squeeze_len).quantile(q)
    compression = (range_norm <= threshold).astype(float)

    # Canal para ruptura y stop: máximo/mínimo de las squeeze_len barras
    # PREVIAS a la actual (excluye la barra en curso) -> desplazado una barra.
    channel_high = roll_high_incl.shift(1)
    channel_low = roll_low_incl.shift(1)

    # Media móvil de salida (causal, trailing).
    exit_ma = close.rolling(exit_len, min_periods=exit_len).mean()

    out = pd.DataFrame(
        {
            "range_norm": range_norm,
            "compression_threshold": threshold,
            "compression": compression,
            "channel_high": channel_high,
            "channel_low": channel_low,
            "exit_ma": exit_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, squeeze_len, pct_thr, exit_len, hold_max):
    ind = indicators(df, squeeze_len, pct_thr, exit_len, hold_max)

    close = df["close"]
    compression_prev = ind["compression"].shift(1).fillna(0.0) >= 1.0
    breakout = close > ind["channel_high"]
    raw_entry = (compression_prev & breakout).fillna(False)

    channel_low = ind["channel_low"]
    exit_ma = ind["exit_ma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar = -1
    stop_level = np.nan

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    channel_low_vals = channel_low.values
    exit_ma_vals = exit_ma.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            c = close_vals[i]

            cond_time = bars_held >= hold_max
            cond_stop = (not np.isnan(stop_level)) and (c < stop_level)
            ma_val = exit_ma_vals[i]
            cond_ma = (not np.isnan(ma_val)) and (c < ma_val)

            if cond_ma or cond_time or cond_stop:
                exits.iloc[i] = True
                in_position = False
                entry_bar = -1
                stop_level = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_bar = i
                cl = channel_low_vals[i]
                stop_level = cl if not np.isnan(cl) else np.nan

    return entries, exits