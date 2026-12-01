import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_bps": (0.0, 60.0, "float"),
    "hold_bars": (4, 60, "int"),
    "give_back_bps": (10.0, 250.0, "float"),
}


def _prior_week_high(df):
    # Máximo de la semana calendario (lunes-domingo) previa, conocido solo
    # una vez que esa semana calendario ha cerrado por completo.
    week_id = df.index.to_period("W-SUN")
    weekly_high = df["high"].groupby(week_id).max()
    # Para cada barra, el id de su semana calendario y el de la semana anterior.
    prior_week_id = week_id - 1
    prior_week_high = prior_week_id.map(weekly_high)
    prior_week_high = pd.Series(prior_week_high, index=df.index)
    return prior_week_high


def indicators(df, buffer_bps, hold_bars, give_back_bps):
    prior_week_high = _prior_week_high(df)
    breakout_level = prior_week_high * (1.0 + buffer_bps / 10000.0)
    stop_level = prior_week_high - give_back_bps / 10000.0 * prior_week_high

    out = pd.DataFrame(index=df.index)
    out["prior_week_high"] = prior_week_high
    out["breakout_level"] = breakout_level
    out["stop_level"] = stop_level
    out["close_vs_breakout"] = df["close"] - breakout_level
    return out


def generate_signals(df, buffer_bps, hold_bars, give_back_bps):
    ind = indicators(df, buffer_bps, hold_bars, give_back_bps)
    prior_week_high = ind["prior_week_high"]
    breakout_level = ind["breakout_level"]

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = prior_week_high.notna().values
    close_vals = close.values
    breakout_vals = breakout_level.values
    prior_high_vals = prior_week_high.values

    raw_entry = np.zeros(n, dtype=bool)
    raw_entry[valid] = close_vals[valid] > breakout_vals[valid]

    in_position = False
    entry_idx = -1
    entry_level = np.nan  # nivel de ruptura (máximo de la semana previa) usado al entrar

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_level = prior_high_vals[i]
        else:
            stop_price = entry_level - (give_back_bps / 10000.0) * entry_level
            time_exit = (i - entry_idx) >= hold_bars
            stop_exit = close_vals[i] < stop_price
            if time_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_level = np.nan

    return entries, exits