import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_len": (2, 12, "int"),
    "drop_mult": (0.5, 3.5, "float"),
    "atr_len": (10, 60, "int"),
    "vol_mult": (1.3, 3.0, "float"),
    "rebound_atr": (0.5, 4.0, "float"),
}


def _operable_subset(df):
    """Solo barras cuya hora de broker no es 00:00."""
    hour = df.index.hour
    operable = hour != 0
    sub = df.loc[operable, ["open", "high", "low", "close", "volume"]].copy()
    return sub


def _compute_core(sub, drop_len, drop_mult, atr_len, vol_mult):
    prev_close = sub["close"].shift(1)
    tr = pd.concat(
        [
            sub["high"] - sub["low"],
            (sub["high"] - prev_close).abs(),
            (sub["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()
    # ATR0: ATR vigente ANTES de la ventana de caida (valor en t - drop_len)
    atr0 = atr.shift(drop_len)
    drop = sub["close"] - sub["close"].shift(drop_len)
    # V0: mediana de volume sobre las 50 barras operables que acaban en t-1
    v0 = sub["volume"].shift(1).rolling(50).median()
    entry_cond = (drop <= -drop_mult * atr0) & (sub["volume"] >= vol_mult * v0)
    entry_cond = entry_cond.fillna(False)
    return atr0, drop, v0, entry_cond


def indicators(df, drop_len, drop_mult, atr_len, vol_mult, rebound_atr):
    sub = _operable_subset(df)
    atr0, drop, v0, entry_cond = _compute_core(sub, drop_len, drop_mult, atr_len, vol_mult)

    out = pd.DataFrame(index=df.index)
    out["atr0"] = atr0.reindex(df.index)
    out["drop"] = drop.reindex(df.index)
    out["v0"] = v0.reindex(df.index)
    out["volume_sub"] = sub["volume"].reindex(df.index)
    out["entry_cond_raw"] = entry_cond.reindex(df.index).fillna(False)
    return out


def generate_signals(df, drop_len, drop_mult, atr_len, vol_mult, rebound_atr):
    sub = _operable_subset(df)
    atr0, drop, v0, entry_cond = _compute_core(sub, drop_len, drop_mult, atr_len, vol_mult)

    sub_index = sub.index
    n = len(sub)

    close_vals = sub["close"].values
    atr0_vals = atr0.values
    entry_cond_vals = entry_cond.values

    entries_sub = np.zeros(n, dtype=bool)
    exits_sub = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            c = close_vals[i]
            hit = False
            if c >= entry_price + rebound_atr * entry_atr:
                hit = True
            elif c <= entry_price - 1.5 * entry_atr:
                hit = True
            elif bars_since_entry >= 18:
                hit = True
            if hit:
                exits_sub[i] = True
                in_position = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_since_entry = 0
        else:
            if entry_cond_vals[i] and not np.isnan(atr0_vals[i]):
                entries_sub[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr0_vals[i]
                bars_since_entry = 0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_sub_series = pd.Series(entries_sub, index=sub_index)
    exits_sub_series = pd.Series(exits_sub, index=sub_index)

    entries.loc[entries_sub_series[entries_sub_series].index] = True
    exits.loc[exits_sub_series[exits_sub_series].index] = True

    return entries, exits