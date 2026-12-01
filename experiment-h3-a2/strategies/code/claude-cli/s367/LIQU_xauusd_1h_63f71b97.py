import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.5, 4.0, "float"),
    "med_win": (10, 60, "int"),
    "absorb": (0.55, 0.9, "float"),
    "ma_filtro": (20, 150, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, k_rango, med_win, absorb, ma_filtro, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    mediana_rango = rango.rolling(window=med_win, min_periods=med_win).median()
    ratio_rango = rango / mediana_rango

    bajista = (close < open_).astype(float)

    denom = (high - low).replace(0.0, np.nan)
    pos_cierre = (close - low) / denom
    pos_cierre = pos_cierre.fillna(0.0)

    media_filtro = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["ratio_rango"] = ratio_rango
    out["bajista"] = bajista
    out["pos_cierre"] = pos_cierre
    out["media_filtro"] = media_filtro
    out["sobre_media"] = (close > media_filtro).astype(float)
    return out


def generate_signals(df, k_rango, med_win, absorb, ma_filtro, hold_max):
    ind = indicators(df, k_rango, med_win, absorb, ma_filtro, hold_max)
    high = df["high"]
    close = df["close"]
    n = len(df)

    cond_a = ind["ratio_rango"] > k_rango
    cond_b = ind["bajista"] > 0.5
    cond_c = ind["pos_cierre"] > absorb
    cond_d = ind["sobre_media"] > 0.5

    entry_signal = (cond_a & cond_b & cond_c & cond_d).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_high = np.nan

    close_vals = close.values
    high_vals = high.values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_high = high_vals[i]
        else:
            bars_in_pos += 1
            if close_vals[i] > entry_high or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan

    return entries, exits