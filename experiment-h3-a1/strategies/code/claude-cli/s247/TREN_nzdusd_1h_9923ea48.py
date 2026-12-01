import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_n": (10, 60, "int"),
    "k_band": (0.1, 2.0, "float"),
    "persist_n": (2, 12, "int"),
    "slope_n": (3, 20, "int"),
    "k_atr": (1.0, 5.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, ema_n, k_band, persist_n, slope_n, k_atr):
    close = df["close"]
    ema = close.ewm(span=ema_n, adjust=False).mean()
    atr14 = _atr(df, 14)

    band = ema * (1 + k_band * atr14 / close)
    above_band = close > band
    persist_count = above_band.astype(int).groupby(
        (~above_band).cumsum()
    ).cumsum()

    ema_prev = ema.shift(slope_n)
    slope_up = ema > ema_prev

    below_ema = close < ema

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["atr14"] = atr14
    out["band"] = band
    out["above_band"] = above_band
    out["persist_count"] = persist_count
    out["ema_prev"] = ema_prev
    out["slope_up"] = slope_up
    out["below_ema"] = below_ema
    return out


def generate_signals(df, ema_n, k_band, persist_n, slope_n, k_atr):
    ind = indicators(df, ema_n, k_band, persist_n, slope_n, k_atr)
    close = df["close"]
    atr14 = ind["atr14"]

    persist_ok = ind["persist_count"] >= persist_n
    entries = persist_ok & ind["slope_up"]
    entries = entries.fillna(False)

    exit_ema = ind["below_ema"].fillna(False)

    in_pos = False
    entry_price = np.nan
    exits = pd.Series(False, index=df.index)
    entries_final = pd.Series(False, index=df.index)

    close_vals = close.values
    entries_vals = entries.values
    exit_ema_vals = exit_ema.values
    atr_vals = atr14.values

    for i in range(len(df)):
        if not in_pos:
            if entries_vals[i]:
                in_pos = True
                entry_price = close_vals[i]
                entries_final.iloc[i] = True
        else:
            stop_level = entry_price - k_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
            hit_stop = (not np.isnan(stop_level)) and close_vals[i] < stop_level
            hit_ema_exit = exit_ema_vals[i]
            if hit_stop or hit_ema_exit:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan

    return entries_final, exits