import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "lookback_bars": (4, 36, "int"),
    "ret_thresh": (0.0, 0.03, "float"),
    "hold_bars": (2, 14, "int"),
}


def indicators(df, entry_hour, lookback_bars, ret_thresh, hold_bars):
    close = df["close"]
    prev_close = close.shift(1)

    # Retorno acumulado de las lookback_bars barras cerradas previas a la actual
    lookback_ret = prev_close / close.shift(1 + lookback_bars) - 1.0

    is_entry_hour = (df.index.hour == entry_hour).astype(int)

    out = pd.DataFrame(index=df.index)
    out["lookback_ret"] = lookback_ret
    out["is_entry_hour"] = is_entry_hour
    out["ret_thresh"] = ret_thresh
    return out


def generate_signals(df, entry_hour, lookback_bars, ret_thresh, hold_bars):
    close = df["close"]
    prev_close = close.shift(1)

    lookback_ret = prev_close / close.shift(1 + lookback_bars) - 1.0

    is_entry_hour = df.index.hour == entry_hour
    is_drawdown = lookback_ret < -ret_thresh

    entries = pd.Series(is_entry_hour & is_drawdown.fillna(False), index=df.index)

    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.fillna(False)
    exits = exits.astype(bool)

    return entries, exits