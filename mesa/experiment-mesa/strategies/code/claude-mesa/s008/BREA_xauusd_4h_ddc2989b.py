import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (15, 40, "int"),
    "m_mult": (0.6, 2.0, "float"),
    "tp_mult": (2.0, 4.0, "float"),
    "hold_max": (10, 18, "int"),
}


def indicators(df, w, m_mult, tp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    delta = close.diff()
    sign = np.sign(delta).fillna(0.0)
    sv = sign * volume
    obv = sv.cumsum()

    obv_max_prev = obv.shift(1).rolling(window=w, min_periods=w).max()
    sd_w = sv.shift(1).rolling(window=w, min_periods=w).std(ddof=0)
    hi_prev = high.shift(1).rolling(window=w, min_periods=w).max()

    tr1 = high - df["low"]
    tr2 = (high - close.shift(1)).abs()
    tr3 = (df["low"] - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["obv"] = obv
    out["sv"] = sv
    out["obv_max_prev"] = obv_max_prev
    out["sd_w"] = sd_w
    out["hi_prev"] = hi_prev
    out["atr14"] = atr14
    out["obv_threshold"] = obv_max_prev + m_mult * sd_w
    return out


def generate_signals(df, w, m_mult, tp_mult, hold_max):
    ind = indicators(df, w, m_mult, tp_mult, hold_max)

    close = df["close"]
    close_prev = close.shift(1)

    is_operable = df.index.hour != 0

    cond_obv = ind["obv"] >= ind["obv_threshold"]
    cond_price_inside = close < ind["hi_prev"]
    cond_positive = close > close_prev
    cond_valid = ind["obv_max_prev"].notna() & ind["sd_w"].notna() & ind["hi_prev"].notna()

    raw_entry = cond_obv & cond_price_inside & cond_positive & cond_valid & is_operable
    raw_entry = raw_entry.fillna(False)

    atr14 = ind["atr14"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()
    operable_arr = np.asarray(is_operable)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0
    tp_level = np.nan
    sl_level = np.nan

    for i in range(n):
        if in_position:
            if operable_arr[i]:
                bars_held += 1
                c = close_arr[i]
                hit_tp = (not np.isnan(tp_level)) and c >= tp_level
                hit_sl = (not np.isnan(sl_level)) and c <= sl_level
                hit_time = bars_held >= hold_max
                if hit_tp or hit_sl or hit_time:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    bars_held = 0
                    tp_level = np.nan
                    sl_level = np.nan
            continue

        if raw_entry_arr[i] and operable_arr[i]:
            a = atr_arr[i]
            if not np.isnan(a):
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = a
                bars_held = 0
                tp_level = entry_price + tp_mult * entry_atr
                sl_level = entry_price - 0.5 * tp_mult * entry_atr

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s