import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.001, 0.02, "float"),
    "pct_rango": (0.1, 0.6, "float"),
    "atr_n": (5, 30, "int"),
    "obj_atr": (0.5, 3.0, "float"),
}


def indicators(df, umbral_ret, pct_rango, atr_n, obj_atr):
    day_key = pd.Series(df.index.normalize(), index=df.index)

    daily = df.groupby(day_key).agg(
        d_open=("open", "first"),
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
    )

    daily_prev = daily.shift(1)
    rng = daily_prev["d_high"] - daily_prev["d_low"]
    prev_return = (daily_prev["d_close"] - daily_prev["d_open"]) / daily_prev["d_open"]
    prev_range_pos = (daily_prev["d_close"] - daily_prev["d_low"]) / rng.replace(0, np.nan)

    prev_return_s = pd.Series(prev_return.reindex(day_key).to_numpy(), index=df.index)
    prev_range_pos_s = pd.Series(prev_range_pos.reindex(day_key).to_numpy(), index=df.index)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=1).mean()

    is_first_bar = day_key.ne(day_key.shift(1))
    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_tue_wed_thu = weekday.isin([1, 2, 3])

    out = pd.DataFrame(index=df.index)
    out["prev_return"] = prev_return_s
    out["prev_range_pos"] = prev_range_pos_s
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar
    out["is_tue_wed_thu"] = is_tue_wed_thu
    return out


def generate_signals(df, umbral_ret, pct_rango, atr_n, obj_atr):
    ind = indicators(df, umbral_ret, pct_rango, atr_n, obj_atr)
    day_key = pd.Series(df.index.normalize(), index=df.index)

    entries = (
        ind["is_first_bar"]
        & ind["is_tue_wed_thu"]
        & (ind["prev_return"] < -umbral_ret)
        & (ind["prev_range_pos"] < pct_rango)
    ).fillna(False)

    last_idx_per_day = df.groupby(day_key).apply(lambda g: g.index[-1])
    is_last_bar = pd.Series(df.index.isin(last_idx_per_day.to_numpy()), index=df.index)

    entry_price = pd.Series(np.where(entries, df["close"], np.nan), index=df.index)
    entry_price = entry_price.groupby(day_key).ffill()

    atr_at_entry = pd.Series(np.where(entries, ind["atr"], np.nan), index=df.index)
    atr_at_entry = atr_at_entry.groupby(day_key).ffill()

    target_level = entry_price + obj_atr * atr_at_entry
    target_hit = (df["high"] >= target_level) & entry_price.notna()

    exits = (is_last_bar | target_hit).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits