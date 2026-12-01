import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_rollover": (0, 23, "int"),
    "ma_n": (10, 100, "int"),
    "mom_n": (5, 60, "int"),
    "hold_bars": (3, 48, "int"),
}


def indicators(df, hora_rollover, ma_n, mom_n, hold_bars):
    close = df["close"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    mom_ret = close.pct_change(periods=mom_n)
    is_rollover_hour = (df.index.hour == hora_rollover)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["mom_ret"] = mom_ret
    out["above_sma"] = (close > sma).astype(float)
    out["is_rollover_hour"] = is_rollover_hour.astype(float)

    return out


def generate_signals(df, hora_rollover, ma_n, mom_n, hold_bars):
    close = df["close"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    mom_ret = close.pct_change(periods=mom_n)
    is_rollover_hour = (df.index.hour == hora_rollover)

    above_sma = close > sma
    positive_momentum = mom_ret > 0

    entries = is_rollover_hour & above_sma & positive_momentum
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    below_sma = (close < sma).fillna(False).to_numpy()

    for pos in entry_positions:
        deadline = min(pos + hold_bars, n - 1)
        exit_pos = deadline
        for i in range(pos + 1, deadline + 1):
            if below_sma[i]:
                exit_pos = i
                break
        exits.iloc[exit_pos] = True

    return entries, exits