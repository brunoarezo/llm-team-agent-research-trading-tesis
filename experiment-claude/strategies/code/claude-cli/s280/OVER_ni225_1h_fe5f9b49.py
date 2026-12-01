import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "atr_n": (5, 30, "int"),
    "atr_pct_max": (0.70, 0.98, "float"),
    "session_hour": (0, 23, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, ma_n, atr_n, atr_pct_max, session_hour, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_rank = atr.rolling(250, min_periods=atr_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    is_session_bar = pd.Series(df.index.hour == session_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["atr_rank"] = atr_rank
    out["is_session_bar"] = is_session_bar.astype(float)
    out["close_above_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, ma_n, atr_n, atr_pct_max, session_hour, hold_bars):
    ind = indicators(df, ma_n, atr_n, atr_pct_max, session_hour, hold_bars)

    close = df["close"]
    sma = ind["sma"]
    atr_rank = ind["atr_rank"]
    is_session_bar = ind["is_session_bar"] > 0.5

    valid = sma.notna() & atr_rank.notna()

    entry_condition = (
        is_session_bar
        & valid
        & (close > sma)
        & (atr_rank <= atr_pct_max)
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    idx = df.index
    entry_positions = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=idx)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    entries = entries & ~exits

    return entries, exits