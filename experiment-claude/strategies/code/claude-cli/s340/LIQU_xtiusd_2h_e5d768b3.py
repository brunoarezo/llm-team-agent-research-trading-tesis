import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 22, "int"),
    "n_ma": (5, 40, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_pct": (1.0, 8.0, "float"),
}


def indicators(df, hora_cierre, n_ma, hold_bars, stop_pct):
    close = df["close"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    is_late_session = hour >= hora_cierre

    weakness = close < ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["is_friday"] = is_friday
    out["is_late_session"] = is_late_session
    out["weakness"] = weakness
    out["close"] = close
    return out


def generate_signals(df, hora_cierre, n_ma, hold_bars, stop_pct):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hora_cierre, n_ma, hold_bars, stop_pct)

    entry_condition = (
        ind["is_friday"]
        & ind["is_late_session"]
        & ind["weakness"]
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    entry_vals = entry_condition.values

    in_position = False
    entry_price = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            stop_hit = close_vals[i] <= entry_price * (1.0 - stop_pct / 100.0)
            time_hit = bars_since_entry >= hold_bars

            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_since_entry = 0

    return entries, exits