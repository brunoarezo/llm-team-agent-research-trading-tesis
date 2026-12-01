import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "trend_n": (20, 200, "int"),
    "range_mult": (0.5, 2.5, "float"),
    "exit_n": (5, 30, "int"),
    "atr_stop_mult": (1.0, 5.0, "float"),
}


def indicators(df, don_n, trend_n, range_mult, exit_n, atr_stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr20 = tr.rolling(20).mean()
    atr_prior = atr20.shift(1)

    donchian_high = high.rolling(don_n).max().shift(1)
    exit_low = low.rolling(exit_n).min().shift(1)
    sma_trend = close.rolling(trend_n).mean()

    range_ratio = tr / atr_prior

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_prior": atr_prior,
            "donchian_high": donchian_high,
            "exit_low": exit_low,
            "sma_trend": sma_trend,
            "range_ratio": range_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, trend_n, range_mult, exit_n, atr_stop_mult):
    ind = indicators(df, don_n, trend_n, range_mult, exit_n, atr_stop_mult)

    close = df["close"]
    donchian_high = ind["donchian_high"]
    sma_trend = ind["sma_trend"]
    tr = ind["true_range"]
    atr_prior = ind["atr_prior"]
    exit_low = ind["exit_low"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = np.nan

    close_vals = close.values
    donchian_vals = donchian_high.values
    sma_vals = sma_trend.values
    tr_vals = tr.values
    atr_vals = atr_prior.values
    exit_low_vals = exit_low.values

    for i in range(n):
        c = close_vals[i]

        if not in_position:
            dh = donchian_vals[i]
            sm = sma_vals[i]
            ap = atr_vals[i]
            trv = tr_vals[i]

            if not (np.isnan(dh) or np.isnan(sm) or np.isnan(ap)):
                cond_breakout = c > dh
                cond_trend = c > sm
                cond_expansion = trv > range_mult * ap

                if cond_breakout and cond_trend and cond_expansion:
                    entries.iloc[i] = True
                    in_position = True
                    peak_close = c
        else:
            if c > peak_close:
                peak_close = c

            el = exit_low_vals[i]
            ap = atr_vals[i]

            cond_exit_channel = (not np.isnan(el)) and (c < el)

            if not np.isnan(ap):
                stop_price = peak_close - atr_stop_mult * ap
                cond_exit_stop = c < stop_price
            else:
                cond_exit_stop = False

            if cond_exit_channel or cond_exit_stop:
                exits.iloc[i] = True
                in_position = False
                peak_close = np.nan

    return entries, exits