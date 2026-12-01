import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (20, 250, "int"),
    "pull_window": (3, 20, "int"),
    "max_depth_atr": (0.5, 3.5, "float"),
    "max_hold": (4, 40, "int"),
}


def indicators(df, trend_ma, pull_window, max_depth_atr, max_hold):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(trend_ma, min_periods=trend_ma).mean()
    ma_prev = ma.shift(trend_ma)
    ma_rising = ma > ma_prev

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    # Maximo de cierre previo al retroceso: el mayor cierre de las ultimas
    # pull_window barras EXCLUYENDO la barra actual (solo pasado).
    rolling_max_close_prev = close.shift(1).rolling(pull_window, min_periods=pull_window).max()

    pullback_depth = rolling_max_close_prev - close
    pullback_depth_atr = pullback_depth / atr20

    uptrend = (close > ma) & ma_rising
    shallow_pullback = (pullback_depth_atr >= 0.5) & (pullback_depth_atr <= max_depth_atr)
    resumption_bar = close > open_

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["ma_rising"] = ma_rising.astype(float)
    out["atr20"] = atr20
    out["rolling_max_close_prev"] = rolling_max_close_prev
    out["pullback_depth"] = pullback_depth
    out["pullback_depth_atr"] = pullback_depth_atr
    out["uptrend"] = uptrend.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["resumption_bar"] = resumption_bar.astype(float)
    return out


def generate_signals(df, trend_ma, pull_window, max_depth_atr, max_hold):
    ind = indicators(df, trend_ma, pull_window, max_depth_atr, max_hold)
    close = df["close"]

    ma = ind["ma"]
    uptrend = ind["uptrend"] > 0
    shallow_pullback = ind["shallow_pullback"] > 0
    resumption_bar = ind["resumption_bar"] > 0
    rolling_max_close_prev = ind["rolling_max_close_prev"]

    entries = uptrend & shallow_pullback & resumption_bar
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    target_arr = rolling_max_close_prev.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            target = target_arr[entry_idx]
            cond_target = (not np.isnan(target)) and close_arr[i] > target
            ma_i = ma_arr[i]
            cond_ma = (not np.isnan(ma_i)) and close_arr[i] < ma_i
            cond_hold = bars_held >= max_hold

            if cond_target or cond_ma or cond_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_idx = -1
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            entry_idx = i

    entries = entries & (~exits)
    return entries, exits