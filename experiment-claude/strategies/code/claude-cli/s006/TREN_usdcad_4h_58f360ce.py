import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (240, 480, "int"),
    "n_skip": (60, 180, "int"),
    "n_sma": (30, 120, "int"),
    "n_atr": (10, 40, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, n_largo, n_skip, n_sma, n_atr, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    r_largo = close / close.shift(n_largo) - 1.0
    r_reciente = close / close.shift(n_skip) - 1.0
    momentum_skip = r_largo - r_reciente

    sma = close.rolling(n_sma, min_periods=n_sma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    estado_alcista = (r_largo > 0) & (momentum_skip > 0)

    out = pd.DataFrame(index=df.index)
    out["r_largo"] = r_largo
    out["r_reciente"] = r_reciente
    out["momentum_skip"] = momentum_skip
    out["sma"] = sma
    out["atr"] = atr
    out["estado_alcista"] = estado_alcista.astype(float)
    return out


def generate_signals(df, n_largo, n_skip, n_sma, n_atr, atr_mult):
    ind = indicators(df, n_largo, n_skip, n_sma, n_atr, atr_mult)
    close = df["close"]

    estado_alcista = ind["estado_alcista"] > 0.5
    estado_prev = estado_alcista.shift(1).fillna(False)

    cruce_alcista = estado_alcista & (~estado_prev)
    filtro_tendencia = close > ind["sma"]

    entries = (cruce_alcista & filtro_tendencia).fillna(False)

    n = len(df)
    in_pos = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = ind["sma"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    r_largo_arr = ind["r_largo"].to_numpy()

    position_open = False
    entry_price = np.nan

    for i in range(n):
        if position_open:
            cond_momentum = r_largo_arr[i] < 0
            cond_sma = (not np.isnan(sma_arr[i])) and (close_arr[i] < sma_arr[i])
            cond_atr = (
                (not np.isnan(atr_arr[i]))
                and (not np.isnan(entry_price))
                and (close_arr[i] < entry_price - atr_mult * atr_arr[i])
            )
            if cond_momentum or cond_sma or cond_atr:
                exits[i] = True
                position_open = False
                entry_price = np.nan
        else:
            if entries_arr[i]:
                position_open = True
                entry_price = close_arr[i]
                in_pos[i] = True

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series