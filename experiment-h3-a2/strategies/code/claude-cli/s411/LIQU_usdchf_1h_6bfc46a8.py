import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 8, "int"),
    "caida_mult": (1.0, 3.0, "float"),
    "act_max": (0.6, 1.0, "float"),
    "hold_ma": (10, 30, "int"),
    "hold_max": (6, 20, "int"),
}


def _atr(df, periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo).mean()


def indicators(df, n_barras, caida_mult, act_max, hold_ma, hold_max):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, 14)
    atr_pct = atr / close

    ret_n = close / close.shift(n_barras) - 1.0

    act_ratio = volume.rolling(n_barras).mean() / volume.rolling(50).mean()

    low_min_n = low.rolling(n_barras).min()

    ma_hold = close.rolling(hold_ma).mean()

    umbral_caida = -caida_mult * atr_pct

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["atr_pct"] = atr_pct
    out["act_ratio"] = act_ratio
    out["low_min_n"] = low_min_n
    out["ma_hold"] = ma_hold
    out["umbral_caida"] = umbral_caida
    return out


def generate_signals(df, n_barras, caida_mult, act_max, hold_ma, hold_max):
    close = df["close"]
    ind = indicators(df, n_barras, caida_mult, act_max, hold_ma, hold_max)

    cond_caida = ind["ret_n"] < ind["umbral_caida"]
    cond_act = ind["act_ratio"] < act_max
    cond_no_minimo = close > ind["low_min_n"]

    entries_raw = cond_caida & cond_act & cond_no_minimo
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    close_vals = close.values
    ma_hold_vals = ind["ma_hold"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_since_entry = i - entry_idx
            cond_recuperacion = False
            if i >= 1 and not np.isnan(ma_hold_vals[i]):
                cond_recuperacion = (
                    close_vals[i] > close_vals[i - 1]
                    and close_vals[i] > ma_hold_vals[i]
                )
            cond_tiempo = bars_since_entry >= hold_max

            if cond_recuperacion or cond_tiempo:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits