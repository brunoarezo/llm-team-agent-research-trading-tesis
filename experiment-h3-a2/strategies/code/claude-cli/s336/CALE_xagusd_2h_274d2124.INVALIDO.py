import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "entry_hour": (0, 22, "int"),
    "lookback_bars": (3, 20, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, entry_dow, entry_hour, lookback_bars, hold_bars):
    close = df["close"]

    dow = df.index.dayofweek
    hour = df.index.hour

    is_slot = pd.Series(
        (dow == entry_dow) & (hour == entry_hour), index=df.index
    )

    # Retorno acumulado de las lookback_bars barras cerradas previas
    # (usa datos hasta la barra anterior a la actual, sin incluir la actual)
    prior_close = close.shift(1)
    lookback_start_close = close.shift(1 + lookback_bars)
    cum_return_prior = (prior_close - lookback_start_close) / lookback_start_close

    # Máximo de las lookback_bars barras previas a la entrada
    # (rolling sobre close.shift(1), es decir, excluyendo la barra actual)
    rolling_max_prior = close.shift(1).rolling(window=lookback_bars).max()

    out = pd.DataFrame(index=df.index)
    out["is_slot"] = is_slot.astype(float)
    out["cum_return_prior"] = cum_return_prior
    out["rolling_max_prior"] = rolling_max_prior
    return out


def generate_signals(df, entry_dow, entry_hour, lookback_bars, hold_bars):
    close = df["close"]
    ind = indicators(df, entry_dow, entry_hour, lookback_bars, hold_bars)

    is_slot = ind["is_slot"] > 0.5
    weakness = ind["cum_return_prior"] < 0

    entries = (is_slot & weakness).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    rolling_max_prior = ind["rolling_max_prior"]

    close_vals = close.to_numpy()
    rmax_vals = rolling_max_prior.to_numpy()
    exits_vals = exits.to_numpy()

    for i in entry_idx:
        ref_max = rmax_vals[i]
        time_exit = min(i + hold_bars, n - 1)
        target = None
        # Buscar salida anticipada: cierre supera el máximo previo a la entrada
        for j in range(i + 1, time_exit + 1):
            if not np.isnan(ref_max) and close_vals[j] > ref_max:
                target = j
                break
        if target is None:
            target = time_exit
        exits_vals[target] = True

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits