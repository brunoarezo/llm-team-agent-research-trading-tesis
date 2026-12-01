import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (15, 80, "int"),
    "k": (0.4, 2.2, "float"),
    "s_mult": (1.0, 4.0, "float"),
    "hold_max": (5, 25, "int"),
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    return atr


def _anchor_index(df, w):
    n = len(df)
    volume = df["volume"].values
    idx = np.arange(n)
    anchor = np.full(n, -1, dtype=np.int64)

    cur_anchor = -1
    for t in range(n):
        if cur_anchor == -1:
            lo = max(0, t - w + 1)
            window_vol = volume[lo:t + 1]
            local_arg = np.argmax(window_vol)
            cur_anchor = lo + local_arg
        else:
            if volume[t] > volume[cur_anchor]:
                cur_anchor = t
            elif t - cur_anchor >= w:
                lo = max(0, t - w + 1)
                window_vol = volume[lo:t + 1]
                local_arg = np.argmax(window_vol)
                cur_anchor = lo + local_arg
        anchor[t] = cur_anchor

    return anchor


def _avwap_from_anchor(df, anchor):
    n = len(df)
    close = df["close"].values
    volume = df["volume"].values
    pv = close * volume

    avwap = np.full(n, np.nan)
    # cumulative sums for quick recompute using segment start
    cum_pv = np.cumsum(pv)
    cum_v = np.cumsum(volume)

    for t in range(n):
        p = anchor[t]
        if p < 0:
            continue
        if p == 0:
            seg_pv = cum_pv[t]
            seg_v = cum_v[t]
        else:
            seg_pv = cum_pv[t] - cum_pv[p - 1]
            seg_v = cum_v[t] - cum_v[p - 1]
        if seg_v > 0:
            avwap[t] = seg_pv / seg_v

    return avwap


def indicators(df, w, k, s_mult, hold_max):
    atr14 = _atr14(df)
    anchor = _anchor_index(df, w)
    avwap = _avwap_from_anchor(df, anchor)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["anchor_idx"] = anchor
    out["avwap"] = avwap
    out["threshold"] = out["avwap"] - k * out["atr14"]
    out["dist_to_avwap"] = df["close"] - out["avwap"]
    out["is_operable"] = df.index.hour != 0
    return out


def generate_signals(df, w, k, s_mult, hold_max):
    n = len(df)
    ind = indicators(df, w, k, s_mult, hold_max)

    close = df["close"].values
    atr14 = ind["atr14"].values
    anchor = ind["anchor_idx"].values
    threshold = ind["threshold"].values
    operable = ind["is_operable"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_now = np.zeros(n, dtype=bool)
    valid = ~np.isnan(threshold) & ~np.isnan(close)
    cond_now[valid] = close[valid] <= threshold[valid]

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_anchor = -1
    entry_t = -1
    bars_held = 0

    for t in range(n):
        if not operable[t]:
            continue

        if in_position:
            exit_now = False

            # objetivo: close >= AVWAP recomputado con el ancla de entrada
            p = entry_anchor
            if p >= 0 and p <= t:
                seg_close = close[p:t + 1]
                seg_vol = df["volume"].values[p:t + 1]
                seg_v_sum = seg_vol.sum()
                if seg_v_sum > 0:
                    target_avwap = (seg_close * seg_vol).sum() / seg_v_sum
                    if close[t] >= target_avwap:
                        exit_now = True

            # stop
            if not exit_now and not np.isnan(entry_price) and not np.isnan(entry_atr):
                stop_price = entry_price * (1 - s_mult * entry_atr / entry_price)
                if close[t] <= stop_price:
                    exit_now = True

            # tiempo
            bars_held += 1
            if not exit_now and bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_anchor = -1
                entry_t = -1
                bars_held = 0
            continue

        if not in_position:
            p = anchor[t]
            if p < 0 or p >= t:
                continue
            if not cond_now[t]:
                continue
            # primera barra del episodio: condicion falsa en t-1 con el mismo ancla
            if t - 1 < 0:
                continue
            p_prev = anchor[t - 1]
            if p_prev != p:
                # ancla cambio, se considera primera barra del episodio tambien
                is_first = True
            else:
                is_first = not cond_now[t - 1]

            if not is_first:
                continue

            entries[t] = True
            in_position = True
            entry_price = close[t]
            entry_atr = atr14[t]
            entry_anchor = p
            entry_t = t
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s