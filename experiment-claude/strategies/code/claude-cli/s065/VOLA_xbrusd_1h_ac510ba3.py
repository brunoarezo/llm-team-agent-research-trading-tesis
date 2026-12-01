import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m_impulso": (3, 15, "int"),
    "imp_atr": (0.5, 3.0, "float"),
    "q_vol": (0.10, 0.50, "float"),
    "rango_mult": (0.5, 1.2, "float"),
    "hold": (3, 20, "int"),
}


def indicators(df, m_impulso, imp_atr, q_vol, rango_mult, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    impulse_return = close - close.shift(m_impulso)
    impulse_high = high.rolling(m_impulso, min_periods=m_impulso).max()
    impulse_low = low.rolling(m_impulso, min_periods=m_impulso).min()

    bar_range = high - low
    impulse_avg_range = bar_range.rolling(m_impulso, min_periods=m_impulso).mean()

    vol_pct_rank = volume.rolling(100, min_periods=100).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["impulse_return"] = impulse_return
    out["impulse_return_atr_ratio"] = impulse_return / atr
    out["impulse_high"] = impulse_high
    out["impulse_low"] = impulse_low
    out["bar_range"] = bar_range
    out["impulse_avg_range"] = impulse_avg_range
    out["vol_pct_rank"] = vol_pct_rank
    return out


def generate_signals(df, m_impulso, imp_atr, q_vol, rango_mult, hold):
    ind = indicators(df, m_impulso, imp_atr, q_vol, rango_mult, hold)
    close = df["close"]

    cond_impulso = ind["impulse_return_atr_ratio"] > imp_atr
    cond_vol_baja = ind["vol_pct_rank"] < q_vol
    cond_rango_estrecho = ind["bar_range"] < (rango_mult * ind["impulse_avg_range"])

    entries = cond_impulso & cond_vol_baja & cond_rango_estrecho
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    impulse_high_arr = ind["impulse_high"].to_numpy()
    impulse_low_arr = ind["impulse_low"].to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        target = impulse_high_arr[i]
        invalid = impulse_low_arr[i]
        exit_i = None
        max_j = min(i + hold, n - 1)
        for j in range(i + 1, max_j + 1):
            if close_arr[j] > target or close_arr[j] < invalid:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits