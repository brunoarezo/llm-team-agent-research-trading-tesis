import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "trend_n": (50, 200, "int"),
    "drop_k": (0.3, 2.5, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_down, trend_n, drop_k, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    down_bar = close < prev_close

    def _consec_run(flags):
        run = np.zeros(len(flags), dtype=int)
        cnt = 0
        vals = flags.values
        for i in range(len(vals)):
            if vals[i]:
                cnt += 1
            else:
                cnt = 0
            run[i] = cnt
        return pd.Series(run, index=flags.index)

    consec_down = _consec_run(down_bar)

    close_n_ago = close.shift(n_down)
    drop_amount = close_n_ago - close
    drop_in_atr = drop_amount / atr

    max_prev2 = high.shift(1).rolling(2, min_periods=2).max()

    out = pd.DataFrame(
        {
            "close": close,
            "sma_trend": sma_trend,
            "atr": atr,
            "consec_down": consec_down,
            "drop_amount": drop_amount,
            "drop_in_atr": drop_in_atr,
            "max_prev2": max_prev2,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_down, trend_n, drop_k, atr_n, hold_max):
    ind = indicators(df, n_down, trend_n, drop_k, atr_n, hold_max)
    close = df["close"]

    above_trend = close > ind["sma_trend"]
    enough_consec = ind["consec_down"] >= n_down
    material_drop = ind["drop_in_atr"] >= drop_k

    valid = ind["sma_trend"].notna() & ind["atr"].notna() & ind["drop_in_atr"].notna()

    entries = enough_consec & above_trend & material_drop & valid
    entries = entries.fillna(False)

    exit_target = close > ind["max_prev2"]
    exit_trend_lost = close < ind["sma_trend"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_target_arr = exit_target.fillna(False).to_numpy()
    exit_trend_arr = exit_trend_lost.fillna(False).to_numpy()

    last_exit_covered = -1
    for i in entry_idx:
        if i <= last_exit_covered:
            continue
        limit = min(i + hold_max, n - 1)
        exit_pos = None
        for j in range(i + 1, limit + 1):
            if exit_target_arr[j] or exit_trend_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True
        last_exit_covered = exit_pos

    return entries, exits