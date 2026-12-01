import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (18, 21, "int"),
    "look_n": (3, 12, "int"),
    "hold_bars": (3, 10, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def indicators(df, hora_entrada, look_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las ultimas look_n barras CERRADAS antes de la actual.
    close_prev = close.shift(1)
    ret_look = close_prev / close.shift(1 + look_n) - 1.0

    # Posicion del close cerrado dentro del rango high-low de las look_n barras cerradas previas.
    roll_high = high.shift(1).rolling(look_n).max()
    roll_low = low.shift(1).rolling(look_n).min()
    rng = (roll_high - roll_low).replace(0, np.nan)
    close_pos = (close_prev - roll_low) / rng

    sma24 = close.rolling(24).mean()
    atr14 = _atr(df, 14)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_look"] = ret_look
    out["close_pos"] = close_pos
    out["sma24"] = sma24
    out["atr14"] = atr14
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, look_n, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, look_n, hold_bars, stop_atr)
    close = df["close"]
    n = len(df)

    debilidad = (ind["ret_look"] < 0) & (ind["close_pos"] < (1.0 / 3.0))
    hora_ok = ind["hour"] == hora_entrada

    entries = (hora_ok & debilidad).fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = ind["sma24"].to_numpy()
    atr_vals = ind["atr14"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_at_entry = atr_vals[i]
        if np.isnan(atr_at_entry):
            atr_at_entry = 0.0
        stop_level = entry_price - stop_atr * atr_at_entry

        deadline = min(i + hold_bars, n - 1)
        exit_j = deadline  # salida por tiempo por defecto

        for j in range(i + 1, deadline + 1):
            c = close_vals[j]
            s = sma_vals[j]
            if not np.isnan(s) and c > s:
                exit_j = j
                break
            if c < stop_level:
                exit_j = j
                break

        exits.iloc[exit_j] = True

    return entries, exits