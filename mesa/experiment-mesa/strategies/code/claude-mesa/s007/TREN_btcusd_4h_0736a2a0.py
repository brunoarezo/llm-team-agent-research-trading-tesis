import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q_rank": (0.15, 0.45, "float"),
    "n_adv": (3, 15, "int"),
    "stop_atr": (1.0, 2.5, "float"),
}

_WIN = 250
_ATR_WIN = 12
_HOLD_BARS = 14
_TARGET_MULT = 2.2


def indicators(df, q_rank, n_adv, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    R = close / close.shift(n_adv) - 1.0
    A = volume.rolling(n_adv).sum()

    rank_R = R.rolling(_WIN).apply(
        lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True
    )
    rank_A = A.rolling(_WIN).apply(
        lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True
    )

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_WIN).mean()

    risk = stop_atr * atr
    target = _TARGET_MULT * risk

    out = pd.DataFrame(index=df.index)
    out["R"] = R
    out["A"] = A
    out["rank_R"] = rank_R
    out["rank_A"] = rank_A
    out["atr"] = atr
    out["risk"] = risk
    out["target"] = target

    return out


def generate_signals(df, q_rank, n_adv, stop_atr):
    ind = indicators(df, q_rank, n_adv, stop_atr)
    rank_R = ind["rank_R"]
    rank_A = ind["rank_A"]
    atr = ind["atr"]

    close = df["close"]
    high = df["high"]
    low = df["low"]

    n = len(df)
    hour = df.index.hour

    raw_signal = (rank_R >= (1.0 - q_rank)) & (rank_A <= q_rank)
    raw_signal = raw_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_price = None
    stop_price = None
    target_price = None

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr.values
    hour_vals = hour.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = low_vals[i] <= stop_price
            hit_target = high_vals[i] >= target_price
            hit_time = bars_held >= _HOLD_BARS

            if hit_stop or hit_target:
                if hour_vals[i] == 0:
                    if i + 1 < n:
                        exits.iloc[i + 1] = True
                        in_position = False
                else:
                    exits.iloc[i] = True
                    in_position = False
            elif hit_time:
                if hour_vals[i] == 20:
                    if i + 1 < n:
                        exits.iloc[i + 1] = True
                        in_position = False
                else:
                    exits.iloc[i] = True
                    in_position = False

        if not in_position:
            if i > 0 and raw_signal.iloc[i - 1] and not np.isnan(atr_vals[i - 1]):
                if hour_vals[i - 1] == 20:
                    pass
                elif i < n:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_price = close_vals[i]
                    risk_val = stop_atr * atr_vals[i - 1]
                    stop_price = entry_price - risk_val
                    target_price = entry_price + _TARGET_MULT * risk_val

    return entries, exits