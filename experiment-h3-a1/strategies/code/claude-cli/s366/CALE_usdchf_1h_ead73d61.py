import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (8, 14, "int"),
    "ma_len": (10, 60, "int"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, dia_entrada, hora_entrada, ma_len, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_dia_hora = ((dow == dia_entrada) & (hour == hora_entrada)).astype(int)
    sobre_ma = (close > ma).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["es_dia_hora"] = es_dia_hora
    out["sobre_ma"] = sobre_ma
    return out


def generate_signals(df, dia_entrada, hora_entrada, ma_len, hold_bars):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, dia_entrada, hora_entrada, ma_len, hold_bars)
    ma = ind["ma"]

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Condición evaluada en la barra ya cerrada; la entrada efectiva ocurre
    # en la apertura de la barra siguiente, por lo que se desplaza 1 hacia
    # adelante (shift positivo, no futuro).
    condicion = (dow == dia_entrada) & (hour == hora_entrada) & (close > ma)
    entries = condicion.shift(1, fill_value=False)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())

    low_vals = low.to_numpy()
    close_vals = close.to_numpy()

    for pos in entry_positions:
        entry_low = low_vals[pos]
        exit_pos = None
        limite = min(pos + hold_bars, n - 1)
        for j in range(pos + 1, limite + 1):
            if close_vals[j] < entry_low:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limite
        exits.iloc[exit_pos] = True

    return entries, exits