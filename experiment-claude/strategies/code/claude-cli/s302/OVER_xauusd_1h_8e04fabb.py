import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_win": (24, 168, "int"),
    "pos_max": (0.2, 0.6, "float"),
    "hold_bars": (4, 16, "int"),
    "confirm_bars": (2, 8, "int"),
    "hora_entrada": (17, 22, "int"),
}


def indicators(df, look_win, pos_max, hold_bars, confirm_bars, hora_entrada):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_alto = high.shift(1).rolling(look_win, min_periods=look_win).max()
    rango_bajo = low.shift(1).rolling(look_win, min_periods=look_win).min()

    rango_ancho = rango_alto - rango_bajo
    rango_ancho_safe = rango_ancho.replace(0.0, np.nan)

    pos_rel = (close - rango_bajo) / rango_ancho_safe

    min_confirm = close.shift(1).rolling(confirm_bars, min_periods=confirm_bars).min()

    out = pd.DataFrame(index=df.index)
    out["rango_alto"] = rango_alto
    out["rango_bajo"] = rango_bajo
    out["pos_rel"] = pos_rel
    out["min_confirm"] = min_confirm
    out["hora"] = df.index.hour
    return out


def generate_signals(df, look_win, pos_max, hold_bars, confirm_bars, hora_entrada):
    ind = indicators(df, look_win, pos_max, hold_bars, confirm_bars, hora_entrada)

    es_hora_entrada = ind["hora"] == hora_entrada
    en_parte_baja = ind["pos_rel"] < pos_max
    no_caida_libre = df["close"] > ind["min_confirm"]

    valid = ind["rango_alto"].notna() & ind["rango_bajo"].notna() & ind["pos_rel"].notna() & ind["min_confirm"].notna()

    entries = es_hora_entrada & en_parte_baja & no_caida_libre & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    rango_bajo_vals = ind["rango_bajo"].to_numpy()

    for i in entry_idx:
        stop_low = rango_bajo_vals[i]
        exit_pos = min(i + hold_bars, n - 1)
        j = i + 1
        broke = False
        while j <= exit_pos:
            if close_vals[j] < stop_low:
                exit_pos = j
                broke = True
                break
            j += 1
        exits.iloc[exit_pos] = True

    return entries, exits