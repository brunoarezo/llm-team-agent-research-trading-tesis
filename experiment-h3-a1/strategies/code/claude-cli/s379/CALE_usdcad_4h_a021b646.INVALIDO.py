import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "last_bar_hour": (0, 23, "int"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, entry_dow, last_bar_hour, hold_bars):
    day_key = df.index.normalize()
    day_open = df.groupby(day_key)["open"].transform("first")
    day_return = (df["close"] - day_open) / day_open

    out = pd.DataFrame(index=df.index)
    out["bar_hour"] = df.index.hour
    out["bar_dow"] = df.index.dayofweek
    out["day_open"] = day_open
    out["day_return"] = day_return
    out["is_target_hour"] = (out["bar_hour"] == last_bar_hour).astype(int)
    out["is_target_dow"] = (out["bar_dow"] == entry_dow).astype(int)
    return out


def generate_signals(df, entry_dow, last_bar_hour, hold_bars):
    day_key = df.index.normalize()
    day_open = df.groupby(day_key)["open"].transform("first")
    day_return = (df["close"] - day_open) / day_open

    bar_hour = df.index.hour
    bar_dow = df.index.dayofweek

    # La barra ya cerro: usamos la hora fija (last_bar_hour) como proxy
    # verificable en tiempo real de "ultima barra del dia", sin mirar
    # barras futuras del mismo dia para saber cual es la ultima.
    entries = (bar_dow == entry_dow) & (bar_hour == last_bar_hour) & (day_return < 0)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < len(df)
    exits.iloc[exit_positions[valid]] = True

    return entries, exits