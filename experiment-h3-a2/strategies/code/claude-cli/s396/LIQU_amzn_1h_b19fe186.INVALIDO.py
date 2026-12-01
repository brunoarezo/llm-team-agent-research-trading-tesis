import numpy as np
import pandas as pd

PARAM_SPACE = {
    "tramo_min": (0, 5, "int"),
    "ventana": (1, 4, "int"),
    "caida_min": (0.2, 2.5, "float"),
    "atr_len": (10, 150, "int"),
    "hold_max": (1, 5, "int"),
}


def indicators(df, tramo_min, ventana, caida_min, atr_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    openp = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Fecha de sesión para indexar la posición de la barra dentro de la sesión
    session_date = pd.Series(df.index.date, index=df.index)
    bar_idx = session_date.groupby(session_date).cumcount()
    bar_idx = pd.Series(bar_idx.values, index=df.index)
    session_max_idx = bar_idx.groupby(session_date).transform("max")
    is_last_bar = (bar_idx == session_max_idx)

    # Caída de las dos barras anteriores ya cerradas (open-close > 0 si bajista)
    bar_drop = openp - close
    bearish = close < openp
    bearish2 = (bearish.shift(1) & bearish.shift(2)).astype(bool)
    drop2 = bar_drop.shift(1) + bar_drop.shift(2)

    # Actividad (volumen como proxy de tics) decreciente entre la penúltima y la última barra cerrada
    vol_decr = (volume.shift(1) < volume.shift(2)).astype(bool)

    atr_prev = atr.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr_prev
    out["bar_idx"] = bar_idx
    out["is_last_bar"] = is_last_bar
    out["bearish2"] = bearish2
    out["drop2"] = drop2
    out["vol_decr"] = vol_decr
    out["prev_high"] = high.shift(1)
    return out


def generate_signals(df, tramo_min, ventana, caida_min, atr_len, hold_max):
    ind = indicators(df, tramo_min, ventana, caida_min, atr_len, hold_max)

    in_tramo = (ind["bar_idx"] >= tramo_min) & (ind["bar_idx"] <= tramo_min + ventana)
    cond_entry = (
        in_tramo
        & ind["bearish2"]
        & (ind["drop2"] > caida_min * ind["atr"])
        & ind["vol_decr"]
    )
    cond_entry = cond_entry.fillna(False).to_numpy().copy()

    close_vals = df["close"].to_numpy()
    prev_high_vals = ind["prev_high"].to_numpy()
    is_last_bar_vals = ind["is_last_bar"].fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    hold_count = 0
    entry_ref_high = np.nan

    for i in range(n):
        if in_position:
            hold_count += 1
            cond_exit = False
            if not np.isnan(entry_ref_high) and close_vals[i] > entry_ref_high:
                cond_exit = True
            if hold_count >= hold_max:
                cond_exit = True
            if is_last_bar_vals[i]:
                cond_exit = True
            if cond_exit:
                exits_arr[i] = True
                in_position = False
                entry_ref_high = np.nan
                hold_count = 0
        else:
            if cond_entry[i] and not is_last_bar_vals[i]:
                entries_arr[i] = True
                in_position = True
                hold_count = 0
                entry_ref_high = prev_high_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits