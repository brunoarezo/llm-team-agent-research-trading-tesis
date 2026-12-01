import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_down": (3, 8, "int"),
    "n_vol": (10, 40, "int"),
    "k_vol": (0.5, 3.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_down, n_vol, k_vol, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(n_vol).std()
    sma = close.rolling(n_vol).mean()

    is_down = close < close.shift(1)

    # racha de cierres descendentes consecutivos, usando solo datos pasados
    def consecutive_run(mask):
        run = np.zeros(len(mask), dtype=float)
        count = 0
        vals = mask.values
        for i in range(len(vals)):
            if vals[i]:
                count += 1
            else:
                count = 0
            run[i] = count
        return pd.Series(run, index=mask.index)

    down_streak = consecutive_run(is_down.fillna(False))

    close_shifted = close.shift(n_down)
    cum_ret = np.log(close / close_shifted)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["sma"] = sma
    out["down_streak"] = down_streak
    out["cum_ret"] = cum_ret
    out["vol_threshold"] = -k_vol * vol
    return out


def generate_signals(df, n_down, n_vol, k_vol, hold_bars):
    ind = indicators(df, n_down=n_down, n_vol=n_vol, k_vol=k_vol, hold_bars=hold_bars)
    close = df["close"]

    cond_streak = ind["down_streak"] >= n_down
    cond_cum = ind["cum_ret"] < ind["vol_threshold"]
    cond_below_sma = close < ind["sma"]

    raw_signal = cond_streak & cond_cum & cond_below_sma
    raw_signal = raw_signal.fillna(False)

    # entrada en la apertura de la barra siguiente: la señal calculada en t
    # se traduce en entrada efectiva en t+1
    entries_signal = raw_signal.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_signal.values
    close_arr = close.values
    sma_arr = ind["sma"].values

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_by_sma = (not math.isnan(sma_arr[i])) and (close_arr[i] > sma_arr[i])
            exit_by_time = bars_in_trade >= hold_bars
            if exit_by_sma or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits