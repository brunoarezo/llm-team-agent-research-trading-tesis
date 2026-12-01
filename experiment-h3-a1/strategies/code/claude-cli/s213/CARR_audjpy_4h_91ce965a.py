import pandas as pd

PARAM_SPACE = {
    "ma_len": (50, 300, "int"),
    "slope_n": (5, 60, "int"),
    "pull_n": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.3, 3.0, "float"),
}


def indicators(df, ma_len, slope_n, pull_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma_carry = close.rolling(ma_len, min_periods=ma_len).mean()
    ma_carry_ref = ma_carry.shift(slope_n)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    roll_max_pull = high.rolling(pull_n, min_periods=pull_n).max()
    dist_to_max = roll_max_pull - close

    low_min_prior = low.shift(1).rolling(pull_n, min_periods=pull_n).min()
    high_max_prior = high.shift(1).rolling(pull_n, min_periods=pull_n).max()

    close_pull_ago = close.shift(pull_n)

    out = pd.DataFrame(index=df.index)
    out["ma_carry"] = ma_carry
    out["ma_carry_ref"] = ma_carry_ref
    out["atr"] = atr
    out["dist_to_max"] = dist_to_max
    out["low_min_prior"] = low_min_prior
    out["high_max_prior"] = high_max_prior
    out["close_pull_ago"] = close_pull_ago
    return out


def generate_signals(df, ma_len, slope_n, pull_n, atr_n, atr_mult):
    ind = indicators(df, ma_len, slope_n, pull_n, atr_n, atr_mult)
    close = df["close"]
    low = df["low"]
    high = df["high"]

    above_ma = close > ind["ma_carry"]
    slope_ok = ind["ma_carry"] >= ind["ma_carry_ref"]
    pullback = close < ind["close_pull_ago"]
    shallow = ind["dist_to_max"] < (atr_mult * ind["atr"])
    not_new_low = low > ind["low_min_prior"]

    entries = above_ma & slope_ok & pullback & shallow & not_new_low
    entries = entries.fillna(False).astype(bool)

    exit_below_ma = close < ind["ma_carry"]
    exit_new_high = high > ind["high_max_prior"]
    exits = exit_below_ma | exit_new_high
    exits = exits.fillna(False).astype(bool)

    return entries, exits