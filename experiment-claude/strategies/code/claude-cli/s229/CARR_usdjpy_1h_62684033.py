import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "pct_comp": (0.20, 0.50, "float"),
    "ma_n": (20, 100, "int"),
    "hold_bars": (8, 24, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def _rolling_percentile_rank(series, window):
    # Percentil (0-1) del valor actual dentro de su propia ventana pasada,
    # usando solo datos hasta t (incluido). No usa información futura.
    def _rank_last(x):
        last = x[-1]
        return (x <= last).sum() / len(x)

    return series.rolling(window=window, min_periods=window).apply(
        _rank_last, raw=True
    )


def indicators(df, atr_n, pct_comp, ma_n, hold_bars):
    atr = _atr(df, atr_n)
    atr_pctile = _rolling_percentile_rank(atr, 250)
    ma_close = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctile"] = atr_pctile
    out["ma_close"] = ma_close
    out["compressed"] = atr_pctile < pct_comp
    out["expanded"] = atr_pctile > 0.85
    out["above_ma"] = df["close"] > ma_close
    out["below_ma"] = df["close"] < ma_close
    return out


def generate_signals(df, atr_n, pct_comp, ma_n, hold_bars):
    ind = indicators(df, atr_n, pct_comp, ma_n, hold_bars)

    compressed = ind["compressed"].fillna(False)
    above_ma = ind["above_ma"].fillna(False)
    expanded = ind["expanded"].fillna(False)
    below_ma = ind["below_ma"].fillna(False)

    raw_entry_cond = compressed & above_ma

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    raw_cond_arr = raw_entry_cond.to_numpy()
    expanded_arr = expanded.to_numpy()
    below_ma_arr = below_ma.to_numpy()

    for t in range(n - 1):
        # Evaluación con la barra t ya cerrada; la acción se aplica en t+1.
        if not in_position:
            if raw_cond_arr[t]:
                entries[t + 1] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            should_exit = (
                bars_in_position >= hold_bars
                or expanded_arr[t]
                or below_ma_arr[t]
            )
            if should_exit:
                exits[t + 1] = True
                in_position = False
                bars_in_position = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s