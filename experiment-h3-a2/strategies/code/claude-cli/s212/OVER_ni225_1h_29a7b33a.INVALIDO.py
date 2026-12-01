import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 4.0, "float"),
    "extreme_frac": (0.05, 0.30, "float"),
}


def _session_frame(df):
    day_key = df.index.normalize()

    g_day = df.groupby(day_key)
    daily = pd.DataFrame({
        "high": g_day["high"].max(),
        "low": g_day["low"].min(),
        "close": g_day["close"].last(),
    })
    daily["prev_close"] = daily["close"].shift(1)

    tr_components = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - daily["prev_close"]).abs(),
            (daily["low"] - daily["prev_close"]).abs(),
        ],
        axis=1,
    )
    daily["tr"] = tr_components.max(axis=1)
    daily["atr"] = daily["tr"].rolling(window=1, min_periods=1).mean()

    day_key_series = pd.Series(day_key, index=df.index)
    prev_close_bar = day_key_series.map(daily["prev_close"])

    running_high = df.groupby(day_key)["high"].cummax()
    running_low = df.groupby(day_key)["low"].cummin()

    pos_in_day = df.groupby(day_key).cumcount()
    size_in_day = df.groupby(day_key)["close"].transform("size")
    is_first_bar = (pos_in_day == 0)
    is_last_bar = (pos_in_day == (size_in_day - 1))

    range_so_far = running_high - running_low
    close_pos = (df["close"] - running_low) / range_so_far
    close_pos = close_pos.replace([np.inf, -np.inf], np.nan)

    day_ret = df["close"] / prev_close_bar - 1.0

    return {
        "day_key": day_key,
        "daily": daily,
        "day_key_series": day_key_series,
        "prev_close_bar": prev_close_bar,
        "close_pos": close_pos,
        "day_ret": day_ret,
        "is_first_bar": is_first_bar,
        "is_last_bar": is_last_bar,
    }


def indicators(df, atr_n, k, extreme_frac):
    sess = _session_frame(df)
    daily = sess["daily"]

    atr_prior = daily["atr"].rolling(window=atr_n, min_periods=atr_n).mean().shift(1)
    atr_pct_prior_daily = atr_prior / daily["prev_close"]
    atr_pct_prior_bar = sess["day_key_series"].map(atr_pct_prior_daily)

    day_ret = sess["day_ret"]
    abs_day_ret = day_ret.abs()
    threshold = atr_pct_prior_bar * k
    close_pos = sess["close_pos"]

    out = pd.DataFrame(index=df.index)
    out["day_ret"] = day_ret
    out["abs_day_ret"] = abs_day_ret
    out["atr_pct_prior"] = atr_pct_prior_bar
    out["threshold"] = threshold
    out["close_pos"] = close_pos
    out["is_first_bar"] = sess["is_first_bar"].astype(float)
    out["is_last_bar"] = sess["is_last_bar"].astype(float)
    out["extreme_frac_value"] = pd.Series(extreme_frac, index=df.index)

    return out


def generate_signals(df, atr_n, k, extreme_frac):
    ind = indicators(df, atr_n, k, extreme_frac)

    is_last_bar = ind["is_last_bar"] > 0.5
    valid = ind["atr_pct_prior"].notna() & ind["day_ret"].notna() & ind["close_pos"].notna()

    band_ok = ind["abs_day_ret"] < ind["threshold"]
    pos_ok = (ind["close_pos"] >= extreme_frac) & (ind["close_pos"] <= (1.0 - extreme_frac))

    raw_entry = band_ok & pos_ok & valid & is_last_bar
    entries = raw_entry.fillna(False).astype(bool)

    exits = entries.shift(1, fill_value=False).astype(bool)

    return entries, exits