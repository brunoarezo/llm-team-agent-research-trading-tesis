import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (10, 20, "int"),
    "eff_max": (0.10, 0.35, "float"),
    "hold": (9, 18, "int"),
    "stop_atr": (1.0, 2.5, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def indicators(df, N, eff_max, hold, stop_atr):
    close = df["close"]

    atr_b = _atr(df, N)

    # Base = las N barras que terminan en t-1.
    # close_{t-1}: close.shift(1); close_{t-1-N}: close.shift(1+N)
    close_tm1 = close.shift(1)
    close_tm1_N = close.shift(1 + N)

    displacement = (close_tm1 - close_tm1_N).abs()

    # camino recorrido: suma de |close[i]-close[i-1]| sobre las N barras de la base
    # las barras de la base son las que terminan en t-1, es decir close[t-1-N+1..t-1]
    abs_diff = close.diff().abs()
    path = abs_diff.rolling(N).sum().shift(1)

    eff = displacement / path.replace(0, np.nan)

    # cierre maximo de la base (N cierres que terminan en t-1)
    base_max_close = close.shift(1).rolling(N).max()

    cushion = 0.15 * atr_b
    breakout_level = base_max_close + cushion

    out = pd.DataFrame(index=df.index)
    out["atr_b"] = atr_b
    out["eff"] = eff
    out["base_max_close"] = base_max_close
    out["breakout_level"] = breakout_level
    out["close"] = close
    return out


def generate_signals(df, N, eff_max, hold, stop_atr):
    ind = indicators(df, N, eff_max, hold, stop_atr)
    close = df["close"]

    hold_capped = min(hold, 18)

    cond_eff = ind["eff"] <= eff_max
    cond_breakout = close > ind["breakout_level"]

    raw_entry = (cond_eff & cond_breakout).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    atr_at_entry = np.nan

    n = len(df)
    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
                atr_at_entry = ind["atr_b"].iloc[i]
        else:
            bars_held = i - entry_idx
            stop_hit = False
            if not np.isnan(atr_at_entry):
                stop_level = entry_price - stop_atr * atr_at_entry
                if close.iloc[i] < stop_level:
                    stop_hit = True

            hold_hit = bars_held >= hold_capped

            if stop_hit or hold_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                atr_at_entry = np.nan

    return entries, exits