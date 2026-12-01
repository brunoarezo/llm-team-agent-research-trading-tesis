import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (60, 200, "int"),
    "pullback_n": (5, 40, "int"),
    "atr_period": (7, 28, "int"),
    "pullback_atr": (0.3, 2.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_slow, pullback_n, atr_period, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_slow_line = close.rolling(ma_slow, min_periods=ma_slow).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Maximo movil de las pullback_n barras PREVIAS a la actual (excluye la barra actual)
    rolling_max_prev = high.shift(1).rolling(pullback_n, min_periods=pullback_n).max()

    pullback_depth = rolling_max_prev - close
    pullback_threshold = pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma_slow_line
    out["atr"] = atr
    out["rolling_max_prev"] = rolling_max_prev
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_threshold
    out["above_ma"] = close > ma_slow_line
    out["below_recent_high"] = close < rolling_max_prev
    out["shallow_pullback"] = pullback_depth < pullback_threshold
    out["turn_up"] = close > prev_close
    return out


def generate_signals(df, ma_slow, pullback_n, atr_period, pullback_atr, hold_max):
    ind = indicators(df, ma_slow, pullback_n, atr_period, pullback_atr, hold_max)
    close = df["close"]

    entries_raw = (
        ind["above_ma"]
        & ind["below_recent_high"]
        & ind["shallow_pullback"]
        & ind["turn_up"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    ref_high = np.nan  # maximo de referencia (rolling_max_prev) al momento de entrar

    rolling_max_prev = ind["rolling_max_prev"].values
    ma_slow_vals = ind["ma_slow"].values
    close_vals = close.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                bars_in_pos = 0
                ref_high = rolling_max_prev[i]
                entries.iloc[i] = True
        else:
            bars_in_pos += 1
            cond_break = (not np.isnan(ref_high)) and (close_vals[i] > ref_high)
            cond_below_ma = (not np.isnan(ma_slow_vals[i])) and (close_vals[i] < ma_slow_vals[i])
            cond_hold = bars_in_pos >= hold_max

            if cond_break or cond_below_ma or cond_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                ref_high = np.nan

    return entries, exits