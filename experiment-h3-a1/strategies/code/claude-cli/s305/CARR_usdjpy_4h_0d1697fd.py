import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_long": (60, 300, "int"),
    "pullback_n": (5, 40, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "vol_cap": (1.0, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, sma_long, pullback_n, pullback_atr, vol_cap):
    close = df["close"]

    sma = close.rolling(sma_long, min_periods=sma_long).mean()

    tr = _true_range(df)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr_long = tr.rolling(sma_long, min_periods=sma_long).mean()

    rolling_high = close.rolling(pullback_n, min_periods=pullback_n).max()
    pullback = rolling_high - close
    pullback_threshold = pullback_atr * atr14

    recent_tr_mean = tr.rolling(pullback_n, min_periods=pullback_n).mean()
    vol_cap_threshold = vol_cap * atr_long

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma
    out["atr14"] = atr14
    out["atr_long"] = atr_long
    out["rolling_high"] = rolling_high
    out["pullback"] = pullback
    out["pullback_threshold"] = pullback_threshold
    out["recent_tr_mean"] = recent_tr_mean
    out["vol_cap_threshold"] = vol_cap_threshold
    out["above_sma"] = close > sma
    out["contained_pullback"] = pullback < pullback_threshold
    out["vol_ok"] = recent_tr_mean <= vol_cap_threshold

    return out


def generate_signals(df, sma_long, pullback_n, pullback_atr, vol_cap):
    ind = indicators(df, sma_long, pullback_n, pullback_atr, vol_cap)
    close = df["close"]

    entries = (
        ind["above_sma"].fillna(False)
        & ind["contained_pullback"].fillna(False)
        & ind["vol_ok"].fillna(False)
    )

    below_sma = ~ind["above_sma"].fillna(False)

    # Trailing stop por volatilidad: máximo alcanzado desde la entrada.
    trail_mult = pullback_atr * 1.5
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    atr14_arr = ind["atr14"].to_numpy(dtype=float)

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    running_max = -np.inf

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                running_max = close_arr[i]
            continue

        # actualizar máximo alcanzado desde la entrada (incluye la barra actual)
        if close_arr[i] > running_max:
            running_max = close_arr[i]

        atr_i = atr14_arr[i]
        trail_stop_hit = (
            not math.isnan(atr_i)
            and (running_max - close_arr[i]) > trail_mult * atr_i
        )

        sma_exit = bool(below_sma.iloc[i])

        if sma_exit or trail_stop_hit:
            exits_arr[i] = True
            in_position = False
            running_max = -np.inf

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits