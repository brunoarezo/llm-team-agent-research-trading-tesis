import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_percentil": (0.05, 0.30, "float"),
    "rango_mult": (1.1, 2.5, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "ma_largo": (20, 100, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, cierre_percentil, rango_mult, vol_mult, ma_largo, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    pos = (close - low) / rango.replace(0, np.nan)

    rango_media20 = rango.rolling(20).mean()
    vol_media20 = volume.rolling(20).mean()
    ma_largo_serie = close.rolling(ma_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["pos"] = pos
    out["rango_media20"] = rango_media20
    out["vol_media20"] = vol_media20
    out["ma_largo"] = ma_largo_serie
    out["rango_ratio"] = rango / rango_media20.replace(0, np.nan)
    out["vol_ratio"] = volume / vol_media20.replace(0, np.nan)
    return out


def generate_signals(df, cierre_percentil, rango_mult, vol_mult, ma_largo, hold_bars):
    ind = indicators(df, cierre_percentil, rango_mult, vol_mult, ma_largo, hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Usamos la barra ya cerrada: comparamos contra el close/high/low/pos
    # de la barra previa para evitar look-ahead; la señal se evalúa al
    # cierre de cada barra con sus propios valores (ya son de la barra
    # cerrada, no de la barra en curso).
    cond_pos = ind["pos"] <= cierre_percentil
    cond_rango = ind["rango_ratio"] > rango_mult
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_tendencia = close > ind["ma_largo"]

    entry_signal = cond_pos & cond_rango & cond_vol & cond_tendencia
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_rango = np.nan
    bars_in_trade = 0

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target_hit = close_vals[i] > entry_high
            stop_level = entry_low - 0.5 * entry_rango
            stop_hit = close_vals[i] < stop_level
            time_hit = bars_in_trade >= hold_bars

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
            continue

        if entry_sig_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_vals[i]
            entry_low = low_vals[i]
            entry_rango = entry_high - entry_low
            bars_in_trade = 0

    return entries, exits