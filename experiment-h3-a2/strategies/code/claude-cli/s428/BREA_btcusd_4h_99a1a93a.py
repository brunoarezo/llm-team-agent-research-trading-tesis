import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_len": (8, 40, "int"),
    "compress_pct": (0.05, 0.45, "float"),
    "hist_len": (80, 500, "int"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, range_len, compress_pct, hist_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de la ventana cerrada que termina en t-1 (no incluye la barra actual)
    r_high = high.shift(1).rolling(window=range_len).max()
    r_low = low.shift(1).rolling(window=range_len).min()

    width = (r_high - r_low) / close

    # Percentil de la amplitud actual dentro de su propia historia reciente,
    # usando solo información hasta t-1 (width ya está desplazada por construcción
    # de r_high/r_low, pero igual evaluamos el percentil sobre la ventana cerrada
    # en t-1 para no mezclar la barra actual en la distribución histórica).
    width_hist = width.shift(1)

    def rolling_rank_pct(s, win):
        def _pct_rank(x):
            if np.isnan(x[-1]):
                return np.nan
            cur = x[-1]
            valid = x[~np.isnan(x)]
            if len(valid) == 0:
                return np.nan
            return (valid <= cur).sum() / len(valid)
        return s.rolling(window=win, min_periods=max(5, win // 4)).apply(_pct_rank, raw=True)

    width_pctrank = rolling_rank_pct(width_hist, hist_len)

    out = pd.DataFrame(index=df.index)
    out["r_high"] = r_high
    out["r_low"] = r_low
    out["width"] = width
    out["width_pctrank"] = width_pctrank
    out["is_squeeze"] = width_pctrank <= compress_pct
    out["breakout"] = close > r_high
    return out


def generate_signals(df, range_len, compress_pct, hist_len, hold_bars):
    close = df["close"]
    ind = indicators(df, range_len, compress_pct, hist_len, hold_bars)

    entries_raw = (ind["is_squeeze"] & ind["breakout"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_r_high = np.nan

    entries_arr = entries_raw.values
    close_arr = close.values
    r_high_arr = ind["r_high"].values
    n = len(df)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_held += 1
            cond_fail = close_arr[t] < entry_r_high
            cond_time = bars_held >= hold_bars
            if cond_fail or cond_time:
                exits_out[t] = True
                in_position = False
                bars_held = 0
                entry_r_high = np.nan
        else:
            if entries_arr[t]:
                entries_out[t] = True
                in_position = True
                bars_held = 0
                entry_r_high = r_high_arr[t]

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits