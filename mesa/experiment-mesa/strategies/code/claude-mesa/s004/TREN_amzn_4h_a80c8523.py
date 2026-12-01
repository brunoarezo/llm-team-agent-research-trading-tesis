import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_n": (20, 150, "int"),
    "dip_atr": (0.5, 2.5, "float"),
    "target_frac": (0.3, 1.2, "float"),
    "max_hold": (4, 30, "int"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, trend_n, dip_atr, target_frac, max_hold):
    close = df["close"]
    high = df["high"]

    sma_t = close.rolling(window=trend_n, min_periods=trend_n).mean()
    atr20 = _atr(df, 20)

    # hh10: maximo de los high de las 10 barras ANTERIORES a la barra actual
    # (excluye la barra actual, solo info ya cerrada previa)
    hh10 = high.shift(1).rolling(window=10, min_periods=10).max()

    dip = hh10 - close
    dip_threshold = dip_atr * atr20

    out = pd.DataFrame(index=df.index)
    out["sma_t"] = sma_t
    out["atr20"] = atr20
    out["hh10"] = hh10
    out["dip"] = dip
    out["dip_threshold"] = dip_threshold
    out["trend_ok"] = close > sma_t
    out["dip_ok"] = dip >= dip_threshold
    return out


def generate_signals(df, trend_n, dip_atr, target_frac, max_hold):
    close = df["close"]
    ind = indicators(df, trend_n, dip_atr, target_frac, max_hold)

    trend_ok = ind["trend_ok"].fillna(False)
    dip_ok = ind["dip_ok"].fillna(False)
    hh10 = ind["hh10"]
    atr20 = ind["atr20"]

    raw_entry = trend_ok & dip_ok & hh10.notna() & atr20.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_hh10 = np.nan
    entry_atr20 = np.nan
    entry_idx = -1

    close_vals = close.values
    hh10_vals = hh10.values
    atr20_vals = atr20.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            c = close_vals[i]
            target_price = entry_price + target_frac * (entry_hh10 - entry_price)
            invalidation_price = entry_price - 2.0 * entry_atr20
            bars_held = i - entry_idx

            hit_target = c >= target_price
            hit_invalid = c <= invalidation_price
            hit_time = bars_held >= max_hold

            if hit_target or hit_invalid or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_hh10 = np.nan
                entry_atr20 = np.nan
                entry_idx = -1
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_hh10 = hh10_vals[i]
                entry_atr20 = atr20_vals[i]
                entry_idx = i

    return entries, exits