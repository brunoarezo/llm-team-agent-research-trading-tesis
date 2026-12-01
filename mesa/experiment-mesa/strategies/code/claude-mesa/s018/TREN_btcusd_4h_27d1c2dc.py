import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_r": (20, 150, "int"),
    "m_tstat": (0.5, 2.5, "float"),
    "stop_atr": (0.8, 3.5, "float"),
}


def indicators(df, w_r, m_tstat, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)
    r_w = log_close - log_close.shift(w_r)

    log_ret = log_close.diff()
    sigma_bar = log_ret.rolling(window=w_r).std(ddof=0)

    t_trend = r_w / (sigma_bar * math.sqrt(w_r))

    tr = (high - low)
    atr20_raw = tr.rolling(window=20).mean()
    atr20 = atr20_raw.shift(1)

    out = pd.DataFrame(index=df.index)
    out["r_w"] = r_w
    out["sigma_bar"] = sigma_bar
    out["t_trend"] = t_trend
    out["atr20"] = atr20

    return out


def generate_signals(df, w_r, m_tstat, stop_atr):
    ind = indicators(df, w_r, m_tstat, stop_atr)
    t_trend = ind["t_trend"]
    atr20 = ind["atr20"]

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = df.index.hour == 0

    in_position = False
    entry_idx = None
    M = None
    atr20_e = None
    bars_held = 0

    t_trend_vals = t_trend.values
    close_vals = close.values
    atr20_vals = atr20.values
    midnight_vals = is_midnight

    for i in range(n):
        if not in_position:
            cond_signal = (
                not pd.isna(t_trend_vals[i])
                and t_trend_vals[i] >= m_tstat
                and not pd.isna(atr20_vals[i])
            )
            if cond_signal and not midnight_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                M = close_vals[i]
                atr20_e = atr20_vals[i]
                bars_held = 0
        else:
            bars_held = i - entry_idx
            if close_vals[i] > M:
                M = close_vals[i]

            trailing_hit = close_vals[i] <= (M - stop_atr * atr20_e)
            time_hit = bars_held >= 18

            should_exit = trailing_hit or time_hit

            if should_exit:
                if midnight_vals[i]:
                    # delay exit to next bar
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                M = None
                atr20_e = None
                bars_held = 0

    return entries, exits