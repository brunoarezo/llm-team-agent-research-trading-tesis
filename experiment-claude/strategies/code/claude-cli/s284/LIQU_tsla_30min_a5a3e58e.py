import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 3.5, "float"),
    "vol_pct": (60.0, 95.0, "float"),
    "vol_lookback": (50, 150, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, k_atr, vol_pct, vol_lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()

    body_move = close - open_
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    vol_lb = int(vol_lookback)
    vol_percentile = volume.rolling(window=vol_lb, min_periods=vol_lb).apply(
        lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False
    )

    capitulation_threshold = -k_atr * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "body_move": body_move,
            "close_position": close_position,
            "vol_percentile": vol_percentile,
            "capitulation_threshold": capitulation_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_atr, vol_pct, vol_lookback, hold_max):
    ind = indicators(df, atr_n, k_atr, vol_pct, vol_lookback, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_capitulation = (
        (ind["body_move"] < ind["capitulation_threshold"])
        & (ind["vol_percentile"] > vol_pct)
        & (ind["close_position"] < (1.0 / 3.0))
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    cap_high = None
    cap_low = None
    cap_atr = None

    hold_max_i = int(hold_max)

    for i in range(n):
        if not in_position:
            if i >= 1 and is_capitulation.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                cap_high = high.iloc[i - 1]
                cap_low = low.iloc[i - 1]
                atr_val = ind["atr"].iloc[i - 1]
                cap_atr = atr_val if pd.notna(atr_val) else 0.0
        else:
            bars_held = i - entry_idx
            stop_level = cap_low - 0.5 * cap_atr
            current_close = close.iloc[i]

            hit_target = current_close > cap_high
            hit_stop = current_close < stop_level
            hit_time = bars_held >= hold_max_i

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                cap_high = None
                cap_low = None
                cap_atr = None

    return entries, exits