import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),      # nº de barras 1h usadas para el ATR previo al inicio de la sesión NY
    "k": (0.3, 3.0, "float"), # múltiplo de ATR que define una caída "anómala" en la última hora de NY
    "h": (2, 15, "int"),      # barras hasta la salida por tiempo (cubre sesión asiática/apertura europea)
    "m": (0.5, 4.0, "float"), # múltiplo de ATR para el take-profit
    "s": (0.5, 4.0, "float"), # múltiplo de ATR para el stop-loss
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n, k, h, m, s):
    idx = df.index
    hour = idx.hour

    # True range y ATR causal: ATR en la barra t solo usa TR de barras hasta t (cerradas).
    tr = _true_range(df)
    atr = tr.rolling(window=n, min_periods=n).mean()

    day = pd.Series(idx.normalize(), index=idx)

    # D = close-open de la barra 20:00-21:00 UTC (última barra de la sesión americana).
    d_raw = df["close"] - df["open"]
    d_by_day = d_raw.where(hour == 20).groupby(day).last()

    # ATR_n calculado con la barra que cierra a las 13:00 UTC (última barra ya cerrada
    # antes del inicio de la sesión americana, que abre a las 13:00 UTC).
    atr_by_day = atr.where(hour == 12).groupby(day).last()

    entry_mask = hour == 21  # barra que abre a las 21:00 UTC, justo tras el cierre de NY

    d_entry = pd.Series(np.nan, index=idx)
    atr_entry = pd.Series(np.nan, index=idx)
    d_entry.loc[entry_mask] = day.loc[entry_mask].map(d_by_day)
    atr_entry.loc[entry_mask] = day.loc[entry_mask].map(atr_by_day)

    out = pd.DataFrame(index=idx)
    out["true_range"] = tr
    out["atr_n"] = atr
    out["d_last_ny_bar"] = d_entry
    out["atr_pre_session"] = atr_entry
    out["entry_threshold"] = -k * atr_entry
    out["dislocation_ratio"] = d_entry / atr_entry.replace(0, np.nan)
    return out


def generate_signals(df, n, k, h, m, s):
    ind = indicators(df, n, k, h, m, s)

    d_entry = ind["d_last_ny_bar"]
    atr_entry = ind["atr_pre_session"]

    raw_entry = (d_entry < -k * atr_entry) & d_entry.notna() & atr_entry.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(raw_entry.to_numpy())
    n_bars = len(df)
    open_ = df["open"].to_numpy()
    close = df["close"].to_numpy()
    atr_vals = atr_entry.to_numpy()

    last_occupied = -1  # no reabrir posición mientras otra sigue viva

    for pos in entry_positions:
        if pos <= last_occupied:
            continue

        ref_atr = atr_vals[pos]
        if not np.isfinite(ref_atr) or ref_atr <= 0:
            continue

        entry_price = open_[pos]
        entries.iloc[pos] = True

        limit = min(pos + h, n_bars - 1)
        exit_pos = limit
        hit = False
        for j in range(pos + 1, limit + 1):
            diff = close[j] - entry_price
            if diff >= m * ref_atr or diff <= -s * ref_atr:
                exit_pos = j
                hit = True
                break

        exits.iloc[exit_pos] = True
        last_occupied = exit_pos

    return entries, exits