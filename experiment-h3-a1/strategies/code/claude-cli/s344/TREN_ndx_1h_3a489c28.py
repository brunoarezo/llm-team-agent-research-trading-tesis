import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 4, "int"),
    "ma_long": (20, 100, "int"),
    "slope_lag": (3, 20, "int"),
    "pullback_pct": (0.3, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_down, ma_long, slope_lag, pullback_pct, hold_max):
    close = df["close"]

    ma = close.rolling(ma_long, min_periods=ma_long).mean()
    ma_shifted = ma.shift(slope_lag)
    ma_slope_up = ma > ma_shifted

    down_move = close < close.shift(1)
    consec_down = down_move.astype(int).groupby(
        (~down_move).cumsum()
    ).cumsum()

    roll_max_close = close.rolling(ma_long, min_periods=ma_long).max()
    pullback_depth = (roll_max_close - close) / roll_max_close * 100.0

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma
    out["ma_shifted"] = ma_shifted
    out["ma_slope_up"] = ma_slope_up
    out["consec_down"] = consec_down
    out["roll_max_close"] = roll_max_close
    out["pullback_depth"] = pullback_depth
    out["above_ma"] = close > ma
    return out


def generate_signals(df, n_down, ma_long, slope_lag, pullback_pct, hold_max):
    close = df["close"]
    ind = indicators(df, n_down, ma_long, slope_lag, pullback_pct, hold_max)

    entry_condition = (
        (ind["consec_down"] >= n_down)
        & ind["above_ma"]
        & ind["ma_slope_up"]
        & (ind["pullback_depth"] >= pullback_pct)
    )
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    # máximo de los n_down cierres previos a la entrada (ventana anterior a la barra de señal)
    prior_max = close.shift(1).rolling(n_down, min_periods=n_down).max()

    close_vals = close.values
    ma_vals = ind["ma_long"].values
    entry_sig = entry_condition.values
    prior_max_vals = prior_max.values

    for i in range(n):
        if not in_position:
            if entry_sig[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                exit_level = prior_max_vals[i]
        else:
            bars_held = i - entry_idx
            cond_target = (
                not np.isnan(exit_level) and close_vals[i] > exit_level
            )
            cond_time = bars_held >= hold_max
            cond_ma = (
                not np.isnan(ma_vals[i]) and close_vals[i] < ma_vals[i]
            )
            if cond_target or cond_time or cond_ma:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits