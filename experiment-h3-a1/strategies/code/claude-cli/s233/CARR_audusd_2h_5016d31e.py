import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (30, 150, "int"),
    "atr_n": (7, 30, "int"),
    "pct_entry": (0.15, 0.45, "float"),
    "vol_regime_n": (100, 400, "int"),
    "hold_max": (20, 120, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, sma_len, atr_n, pct_entry, vol_regime_n, hold_max):
    sma = df["close"].rolling(sma_len, min_periods=sma_len).mean()
    atr = _atr(df, atr_n)

    atr_pct_rank = atr.rolling(vol_regime_n, min_periods=vol_regime_n).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else np.nan,
        raw=True,
    )
    atr_median = atr.rolling(vol_regime_n, min_periods=vol_regime_n).median()

    above_sma = df["close"] > sma

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "atr_pct_rank": atr_pct_rank,
            "atr_median": atr_median,
            "above_sma": above_sma.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_len, atr_n, pct_entry, vol_regime_n, hold_max):
    ind = indicators(df, sma_len, atr_n, pct_entry, vol_regime_n, hold_max)

    above_sma = df["close"] > ind["sma"]
    vol_contracted = ind["atr_pct_rank"] < pct_entry

    entry_condition = above_sma & vol_contracted
    entries = entry_condition.shift(1, fill_value=False)

    below_sma = df["close"] < ind["sma"]
    vol_expanded = ind["atr"] > ind["atr_median"]
    exit_condition = below_sma | vol_expanded

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_condition.to_numpy()
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits