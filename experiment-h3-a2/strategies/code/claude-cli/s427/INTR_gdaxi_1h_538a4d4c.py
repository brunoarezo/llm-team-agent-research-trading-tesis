import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (10, 22, "int"),
    "session_len": (3, 12, "int"),
    "regime_len": (100, 900, "int"),
    "hold_bars": (2, 16, "int"),
}


def indicators(df, entry_hour, session_len, regime_len, hold_bars):
    close = df["close"]

    sma_regime = close.rolling(window=regime_len, min_periods=regime_len).mean()

    session_return = close - close.shift(session_len)

    is_session_close_bar = (df.index.hour == entry_hour).astype(bool)
    is_session_close_bar = pd.Series(is_session_close_bar, index=df.index)

    above_regime = close > sma_regime

    out = pd.DataFrame(index=df.index)
    out["sma_regime"] = sma_regime
    out["session_return"] = session_return
    out["is_session_close_bar"] = is_session_close_bar.astype(float)
    out["above_regime"] = above_regime.astype(float)
    out["close"] = close

    return out


def generate_signals(df, entry_hour, session_len, regime_len, hold_bars):
    ind = indicators(df, entry_hour, session_len, regime_len, hold_bars)

    close = ind["close"]
    sma_regime = ind["sma_regime"]
    session_return = ind["session_return"]
    is_session_close_bar = ind["is_session_close_bar"] > 0.5
    above_regime = ind["above_regime"] > 0.5

    weak_session = session_return <= 0

    raw_entry = is_session_close_bar & weak_session & above_regime & sma_regime.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    sma_vals = sma_regime.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held += 1
            regime_break = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            if bars_held >= hold_bars or regime_break:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits