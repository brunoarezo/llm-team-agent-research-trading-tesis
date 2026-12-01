import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (60, 400, "int"),
    "vol_n": (10, 60, "int"),
    "k_entry": (1.0, 4.0, "float"),
    "k_exit_buffer": (0.0, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, anchor_n, vol_n, k_entry, k_exit_buffer, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    log_ratio = np.log(ratio)

    # Ancla: media simple del cociente sobre ventana larga, cerrada en la barra previa.
    anchor = ratio.rolling(anchor_n, min_periods=anchor_n).mean().shift(1)
    log_anchor = np.log(anchor)

    # Desviación: std de los retornos logarítmicos del cociente sobre ventana corta,
    # también cerrada en la barra previa.
    log_ratio_returns = log_ratio.diff()
    vol = log_ratio_returns.rolling(vol_n, min_periods=vol_n).std().shift(1)

    scale = math.sqrt(anchor_n / vol_n)
    band_entry = k_entry * vol * scale
    band_exit = k_exit_buffer * vol * scale

    upper_entry = log_anchor + band_entry
    lower_entry = log_anchor - band_entry
    upper_exit = log_anchor + band_exit
    lower_exit = log_anchor - band_exit

    deviation = log_ratio - log_anchor

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["log_ratio"] = log_ratio
    out["anchor"] = anchor
    out["log_anchor"] = log_anchor
    out["vol"] = vol
    out["band_entry"] = band_entry
    out["band_exit"] = band_exit
    out["upper_entry"] = upper_entry
    out["lower_entry"] = lower_entry
    out["upper_exit"] = upper_exit
    out["lower_exit"] = lower_exit
    out["deviation"] = deviation
    return out


def generate_signals(df_a, df_b, anchor_n, vol_n, k_entry, k_exit_buffer, hold_max):
    ind = indicators(df_a, df_b, anchor_n, vol_n, k_entry, k_exit_buffer, hold_max)

    log_ratio = ind["log_ratio"]
    log_anchor = ind["log_anchor"]
    lower_entry = ind["lower_entry"]
    upper_entry = ind["upper_entry"]
    lower_exit = ind["lower_exit"]
    upper_exit = ind["upper_exit"]

    valid = log_anchor.notna() & lower_entry.notna() & upper_entry.notna()

    # Evaluado con la barra ya cerrada (todos los componentes usan .shift(1) para
    # la referencia y el propio close de la barra actual, que ya está cerrado
    # cuando el motor procesa la señal).
    raw_long_entry = (log_ratio < lower_entry) & valid
    raw_short_entry = (log_ratio > upper_entry) & valid

    n = len(log_ratio)
    entries_long = pd.Series(False, index=log_ratio.index)
    exits_long = pd.Series(False, index=log_ratio.index)
    entries_short = pd.Series(False, index=log_ratio.index)
    exits_short = pd.Series(False, index=log_ratio.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    log_ratio_vals = log_ratio.values
    lower_exit_vals = lower_exit.values
    upper_exit_vals = upper_exit.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        lr = log_ratio_vals[i]

        if position == 1:
            bars_in_pos += 1
            le = lower_exit_vals[i]
            reverted = (not np.isnan(le)) and (lr >= le)
            timed_out = bars_in_pos >= hold_max
            if reverted or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            ue = upper_exit_vals[i]
            reverted = (not np.isnan(ue)) and (lr <= ue)
            timed_out = bars_in_pos >= hold_max
            if reverted or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short