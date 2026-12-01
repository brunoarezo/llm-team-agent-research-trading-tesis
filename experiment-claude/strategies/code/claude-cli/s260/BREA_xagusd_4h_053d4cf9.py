import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "part_mult": (0.8, 2.5, "float"),
    "trend_n": (20, 120, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, don_n, part_mult, trend_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    exit_n = max(int(round(don_n / 2)), 2)

    donchian_entry_high = close.shift(1).rolling(don_n).max()
    donchian_exit_low = close.shift(1).rolling(exit_n).min()

    vol_ma50 = volume.shift(1).rolling(50).mean()
    participation_ratio = volume / vol_ma50

    trend_ma = close.rolling(trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_entry_high"] = donchian_entry_high
    out["donchian_exit_low"] = donchian_exit_low
    out["vol_ma50"] = vol_ma50
    out["participation_ratio"] = participation_ratio
    out["trend_ma"] = trend_ma
    out["atr14"] = atr14
    return out


def generate_signals(df, don_n, part_mult, trend_n, stop_atr):
    close = df["close"]
    ind = indicators(df, don_n, part_mult, trend_n, stop_atr)

    breakout_cond = close > ind["donchian_entry_high"]
    participation_cond = ind["participation_ratio"] > part_mult
    trend_cond = close > ind["trend_ma"]

    entries = (breakout_cond & participation_cond & trend_cond).fillna(False)

    channel_exit_cond = (close < ind["donchian_exit_low"]).fillna(False)

    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr14"].where(entries).ffill()
    stop_level = entry_price - stop_atr * entry_atr
    stop_exit_cond = (close < stop_level).fillna(False)

    exits = (channel_exit_cond | stop_exit_cond).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits