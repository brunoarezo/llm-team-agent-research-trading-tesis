import pandas as pd
import numpy as np

PARAM_SPACE = {
    "short_n": (3, 12, "int"),
    "long_n": (30, 90, "int"),
    "contract_ratio": (0.35, 0.75, "float"),
    "expand_mult": (1.2, 2.4, "float"),
    "trend_n": (20, 80, "int"),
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


def indicators(df, short_n, long_n, contract_ratio, expand_mult, trend_n):
    tr = _true_range(df)
    short_avg_tr = tr.rolling(short_n).mean()
    long_avg_tr = tr.rolling(long_n).mean()
    contraction_ratio = short_avg_tr / long_avg_tr
    trend_ma = df["close"].rolling(trend_n).mean()
    expand_threshold = expand_mult * long_avg_tr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["short_avg_tr"] = short_avg_tr
    out["long_avg_tr"] = long_avg_tr
    out["contraction_ratio"] = contraction_ratio
    out["trend_ma"] = trend_ma
    out["expand_threshold"] = expand_threshold
    out["contract_ratio_param"] = contract_ratio
    return out


def generate_signals(df, short_n, long_n, contract_ratio, expand_mult, trend_n):
    ind = indicators(df, short_n, long_n, contract_ratio, expand_mult, trend_n)

    tr = ind["true_range"]
    contraction_ratio = ind["contraction_ratio"]
    trend_ma = ind["trend_ma"]
    expand_threshold = ind["expand_threshold"]
    long_avg_tr = ind["long_avg_tr"]

    bullish_bar = df["close"] > df["open"]
    above_trend = df["close"] > trend_ma
    contracted = contraction_ratio <= contract_ratio

    entries = contracted & bullish_bar & above_trend
    entries = entries.fillna(False)

    # Stop level: min of the 5 bars prior to entry (excluding current bar)
    stop_level = df["low"].shift(1).rolling(5).min()

    expanded = (tr > expand_threshold) & long_avg_tr.notna()
    stop_hit = df["close"] < stop_level

    exits = (expanded | stop_hit).fillna(False)

    return entries, exits