import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 20, "int"),
    "hold_bars": (1, 4, "int"),
    "act_lookback": (10, 150, "int"),
    "stop_pct": (1.0, 6.0, "float"),
}


def _activity(df):
    # Actividad de tics: usamos el rango relativo de la barra como proxy
    # continuo de actividad (no disponemos de tick count real).
    rng = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    return rng


def indicators(df, entry_hour, hold_bars, act_lookback, stop_pct):
    out = pd.DataFrame(index=df.index)
    out["bar_hour"] = df.index.hour
    act = _activity(df)
    out["activity"] = act
    out["activity_median"] = act.rolling(act_lookback, min_periods=1).median()
    out["is_entry_hour"] = (out["bar_hour"] == entry_hour).astype(int)
    out["active_enough"] = (out["activity"] > out["activity_median"]).astype(int)
    return out


def generate_signals(df, entry_hour, hold_bars, act_lookback, stop_pct):
    ind = indicators(df, entry_hour, hold_bars, act_lookback, stop_pct)

    is_entry_hour = ind["bar_hour"] == entry_hour
    act = ind["activity"]
    act_median = ind["activity_median"]
    active_enough = act > act_median

    entries = (is_entry_hour & active_enough).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        entry_price = close[i]
        exit_i = min(i + hold_bars, n - 1)
        stop_hit_i = None
        # recorrer barras entre la entrada y la salida programada buscando el stop
        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, limit + 1):
            if close[j] <= entry_price * (1 - stop_pct / 100.0):
                stop_hit_i = j
                break
        final_i = stop_hit_i if stop_hit_i is not None else exit_i
        if final_i > i:
            exits.iloc[final_i] = True
        elif final_i == i and i == n - 1:
            exits.iloc[i] = True

    return entries, exits