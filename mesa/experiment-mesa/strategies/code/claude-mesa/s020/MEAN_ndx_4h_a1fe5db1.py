import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_floor": (3, 12, "int"),
    "hold_bars": (4, 16, "int"),
}


def _broker_hour(df):
    # broker = NY+7; usamos la hora del índice tal cual (se asume que el
    # índice ya viene expresado en hora de broker, como indica la tesis).
    return df.index.hour


def indicators(df, n_floor, hold_bars):
    low = df["low"]
    close = df["close"]

    # piso = min(low[t-n_floor] .. low[t-1]), estrictamente pasado
    piso = low.shift(1).rolling(window=n_floor, min_periods=n_floor).min()

    hour = pd.Series(_broker_hour(df), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["piso"] = piso
    out["hour"] = hour
    out["low"] = low
    out["close"] = close
    out["close_prev"] = close.shift(1)
    return out


def generate_signals(df, n_floor, hold_bars):
    low = df["low"]
    close = df["close"]
    close_prev = close.shift(1)

    piso = low.shift(1).rolling(window=n_floor, min_periods=n_floor).min()

    hour = pd.Series(_broker_hour(df), index=df.index)
    valid_hour = hour.isin([16, 20])

    cond1 = low < piso
    cond2 = close > piso
    cond3 = close < close_prev

    raw_entry = valid_hour & cond1 & cond2 & cond3
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    piso_vals = piso.to_numpy()
    close_vals = close.to_numpy()
    hour_vals = hour.to_numpy()
    entry_vals = raw_entry.to_numpy()

    in_position = False
    exit_idx = -1
    entry_piso = np.nan

    for i in range(n):
        if in_position:
            # salida anticipada: hora != 0 y close < piso barrido en la entrada
            if hour_vals[i] != 0 and not np.isnan(entry_piso) and close_vals[i] < entry_piso:
                exits.iloc[i] = True
                in_position = False
                exit_idx = -1
                entry_piso = np.nan
            elif i >= exit_idx and exit_idx != -1:
                # llegó la barra de salida programada
                if hour_vals[i] == 0:
                    # posponer al cierre de la siguiente barra de las 04:00
                    continue
                else:
                    exits.iloc[i] = True
                    in_position = False
                    exit_idx = -1
                    entry_piso = np.nan
            continue

        if entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_piso = piso_vals[i]
            exit_idx = i + hold_bars
            if exit_idx >= n:
                exit_idx = n - 1

    return entries, exits