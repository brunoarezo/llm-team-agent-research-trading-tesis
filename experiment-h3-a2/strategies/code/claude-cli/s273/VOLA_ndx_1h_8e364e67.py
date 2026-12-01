import numpy as np
import pandas as pd


PARAM_SPACE = {
    "n_comp": (3, 15, "int"),
    "ratio_comp": (0.2, 1.5, "float"),
    "n_sesgo": (3, 20, "int"),
    "entry_hour": (0, 23, "int"),
    "n_hold": (1, 8, "int"),
}

_N_ATR = 14
_N_FILTRO = 50
_K_EXP = 1.5


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    a = high - low
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, n_comp, ratio_comp, n_sesgo, entry_hour, n_hold):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(_N_ATR, min_periods=_N_ATR).mean()

    comp_avg_tr = tr.rolling(n_comp, min_periods=n_comp).mean()
    comp_ratio = comp_avg_tr / atr

    sma_filtro = close.rolling(_N_FILTRO, min_periods=_N_FILTRO).mean()
    bias_prev_close = close.shift(n_sesgo)

    is_bar_b = pd.Series((df.index.hour == entry_hour).astype(float), index=df.index)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "comp_avg_tr": comp_avg_tr,
            "comp_ratio": comp_ratio,
            "sma_filtro": sma_filtro,
            "bias_prev_close": bias_prev_close,
            "is_bar_b": is_bar_b,
        },
        index=df.index,
    )
    _ = n_hold
    return out


def generate_signals(df, n_comp, ratio_comp, n_sesgo, entry_hour, n_hold):
    ind = indicators(df, n_comp, ratio_comp, n_sesgo, entry_hour, n_hold)
    close = df["close"]
    low = df["low"]

    is_bar_b = ind["is_bar_b"] > 0.5
    cond_comp = (ind["comp_ratio"] < ratio_comp).fillna(False)
    cond_bias = (close > ind["bias_prev_close"]).fillna(False)
    cond_filtro = (close > ind["sma_filtro"]).fillna(False)

    raw_entry = (is_bar_b & cond_comp & cond_bias & cond_filtro).fillna(False)

    n = len(df)
    close_v = close.to_numpy()
    low_v = low.to_numpy()
    tr_v = ind["tr"].to_numpy()
    atr_v = ind["atr"].to_numpy()
    raw_entry_v = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    low_b = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1

            expansion_exit = (not np.isnan(atr_v[i])) and (tr_v[i] > _K_EXP * atr_v[i])
            invalidation_exit = close_v[i] < low_b
            time_exit = bars_held >= n_hold

            if expansion_exit or invalidation_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
                low_b = np.nan
        else:
            if raw_entry_v[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                low_b = low_v[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits