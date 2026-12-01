import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_win": (60, 400, "int"),
    "pull_atr": (1.5, 5.0, "float"),
    "tgt_frac": (0.3, 1.8, "float"),
    "hold_max": (10, 50, "int"),
}


def _atr(df, n=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, trend_win, pull_atr, tgt_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr20 = _atr(df, 20)
    sma_trend = close.rolling(trend_win, min_periods=trend_win).mean()
    h60 = close.rolling(60, min_periods=60).max().shift(1)
    pullback_depth = h60 - low
    pullback_thresh = pull_atr * atr20
    swing_high_prev = high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["sma_trend"] = sma_trend
    out["h60"] = h60
    out["pullback_depth"] = pullback_depth
    out["pullback_thresh"] = pullback_thresh
    out["swing_high_prev"] = swing_high_prev
    out["is_hour_00"] = df.index.hour == 0
    return out


def generate_signals(df, trend_win, pull_atr, tgt_frac, hold_max):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, trend_win, pull_atr, tgt_frac, hold_max)
    atr20 = ind["atr20"]
    sma_trend = ind["sma_trend"]
    h60 = ind["h60"]
    pullback_depth = ind["pullback_depth"]
    pullback_thresh = ind["pullback_thresh"]
    swing_high_prev = ind["swing_high_prev"]
    is_hour_00 = ind["is_hour_00"].to_numpy()

    cond_trend = (close > sma_trend).to_numpy()
    cond_pull = (pullback_depth >= pullback_thresh).to_numpy()
    cond_turn = (close > swing_high_prev).to_numpy()
    valid = (
        ~np.isnan(atr20.to_numpy())
        & ~np.isnan(sma_trend.to_numpy())
        & ~np.isnan(h60.to_numpy())
    )

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    E = Lo = A = P = 0.0
    bars_held = 0
    pending_exit_idx = None  # index deferred because it fell on 00:00

    for t in range(n):
        # Handle a close deferred from a previous 00:00 bar.
        if pending_exit_idx is not None:
            exits[t] = True
            in_position = False
            pending_exit_idx = None
            continue

        if in_position:
            bars_held += 1
            target_hit = close_arr[t] >= E + tgt_frac * P
            invalid_hit = close_arr[t] <= Lo - 0.5 * A
            time_hit = bars_held >= hold_max

            if target_hit or invalid_hit or time_hit:
                if is_hour_00[t]:
                    pending_exit_idx = t
                else:
                    exits[t] = True
                    in_position = False
            continue

        if not valid[t]:
            continue
        if is_hour_00[t]:
            continue
        if cond_trend[t] and cond_pull[t] and cond_turn[t]:
            entries[t] = True
            in_position = True
            E = close_arr[t]
            Lo = low_arr[t]
            A = atr20.to_numpy()[t]
            P = h60.to_numpy()[t] - Lo
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits