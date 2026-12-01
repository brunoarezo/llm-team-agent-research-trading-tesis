import pandas as pd
import numpy as np

PARAM_SPACE = {
    "win": (20, 120, "int"),
    "pct_low": (5.0, 30.0, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, win, pct_low, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()

    # percentil rolling del retorno (sin usar información futura: cada valor
    # usa solo las 'win' barras cerradas anteriores, incluida la actual)
    def rolling_pctile(x):
        if len(x) < 2 or np.isnan(x[-1]):
            return np.nan
        return (x < x[-1]).sum() / (len(x) - 1) * 100.0

    ret_pctile = ret.rolling(window=win, min_periods=max(5, win // 4)).apply(
        rolling_pctile, raw=True
    )

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_pctile"] = ret_pctile
    out["close_pos_in_range"] = close_pos_in_range
    out["ma"] = ma
    out["close_below_ma"] = close < ma
    return out


def generate_signals(df, win, pct_low, ma_n, hold_max):
    ind = indicators(df, win, pct_low, ma_n, hold_max)
    close = df["close"]

    weak_bar = (
        (ind["ret_pctile"] < pct_low)
        & (ind["close_pos_in_range"] < 0.33)
        & ind["close_below_ma"]
    )
    weak_bar = weak_bar.fillna(False)

    # entrar en la barra siguiente al cierre débil
    raw_entry = weak_bar.shift(1).fillna(False)

    above_ma = (close > ind["ma"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            if above_ma.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits