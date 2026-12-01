import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_short": (5, 30, "int"),
    "donchian_long": (40, 150, "int"),
    "trend_len": (20, 100, "int"),
    "max_hold": (5, 80, "int"),
}


def indicators(df, donchian_short, donchian_long, trend_len, max_hold):
    donchian_short = int(donchian_short)
    donchian_long = int(donchian_long)
    trend_len = int(trend_len)
    max_hold = int(max_hold)

    low_short = df["low"].rolling(donchian_short, min_periods=donchian_short).min()
    high_short = df["high"].rolling(donchian_short, min_periods=donchian_short).max()
    low_long = df["low"].rolling(donchian_long, min_periods=donchian_long).min()
    sma_trend = df["close"].rolling(trend_len, min_periods=trend_len).mean()

    low_long_shifted = low_long.shift(donchian_long)
    long_structure_up = low_long > low_long_shifted

    out = pd.DataFrame(
        {
            "low_short": low_short,
            "high_short": high_short,
            "low_long": low_long,
            "low_long_shifted": low_long_shifted,
            "long_structure_up": long_structure_up.astype(float),
            "sma_trend": sma_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_short, donchian_long, trend_len, max_hold):
    donchian_short = int(donchian_short)
    donchian_long = int(donchian_long)
    trend_len = int(trend_len)
    max_hold = int(max_hold)

    ind = indicators(df, donchian_short, donchian_long, trend_len, max_hold)

    low_short_prev = ind["low_short"].shift(1)
    high_short_prev = ind["high_short"].shift(1)
    long_structure_up = ind["long_structure_up"] == 1.0

    entries = (
        (df["close"] <= low_short_prev)
        & long_structure_up
        & (df["close"] > ind["sma_trend"])
    )

    exits_signal = (df["close"] >= high_short_prev) | (df["close"] < ind["sma_trend"])

    # Forzar salida tras max_hold barras desde cada entrada, sin usar datos futuros.
    entry_positions = np.where(entries.to_numpy(), np.arange(len(df)), -1)
    last_entry_idx = pd.Series(entry_positions, index=df.index).replace(-1, np.nan).ffill()
    bar_positions = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bar_positions - last_entry_idx
    hold_expired = bars_since_entry >= max_hold

    exits = (exits_signal | hold_expired) & last_entry_idx.notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits