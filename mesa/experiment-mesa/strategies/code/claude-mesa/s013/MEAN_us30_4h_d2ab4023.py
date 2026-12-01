import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (1.05, 2.15, "float"),
    "hold_bars": (3, 6, "int"),
}


def _broker_hour(df):
    idx = df.index
    if hasattr(idx, "hour"):
        return pd.Series(idx.hour, index=idx)
    return pd.Series(pd.to_datetime(idx).hour, index=idx)


def indicators(df, drop_pct, hold_bars):
    close = df["close"]
    hour = _broker_hour(df)
    is_ref_hour = (hour == 20)

    # close[t-6]: cierre de la barra de hora 20 de la jornada anterior
    ref_close = close.shift(6)
    valid_ref = is_ref_hour & is_ref_hour.shift(6).fillna(False).astype(bool)

    r24 = (close / ref_close - 1.0).where(valid_ref)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_ref_hour"] = is_ref_hour
    out["ref_close"] = ref_close
    out["r24"] = r24
    return out


def generate_signals(df, drop_pct, hold_bars):
    close = df["close"]
    n = len(df)
    ind = indicators(df, drop_pct, hold_bars)
    hour = ind["hour"]
    is_ref_hour = ind["is_ref_hour"].fillna(False).astype(bool)
    ref_close = ind["ref_close"]
    r24 = ind["r24"]

    threshold = -drop_pct / 100.0
    raw_entry = is_ref_hour & (r24 <= threshold) & ref_close.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    entry_ref_close = np.nan
    held_operable_bars = 0

    raw_entry_arr = raw_entry.to_numpy()
    hour_arr = hour.to_numpy()
    close_arr = close.to_numpy()
    ref_close_arr = ref_close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        operable = hour_arr[i] != 0

        if position_open:
            if operable:
                held_operable_bars += 1
                reverted = close_arr[i] >= entry_ref_close
                exhausted = held_operable_bars >= hold_bars
                if reverted or exhausted:
                    exits_arr[i] = True
                    position_open = False
                    entry_ref_close = np.nan
                    held_operable_bars = 0
            # si no es operable, se difiere la salida, no cuenta como tenencia
            continue

        # no hay posicion abierta: evaluar entrada
        if raw_entry_arr[i]:
            entries_arr[i] = True
            position_open = True
            entry_ref_close = ref_close_arr[i]
            held_operable_bars = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits