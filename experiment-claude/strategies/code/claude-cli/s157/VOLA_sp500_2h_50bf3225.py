import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_contrac": (0.05, 0.45, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_bars": (5, 60, "int"),
}

_PCTL_WINDOW = 500


def _rolling_percentile(series, window):
    """Percentil (0-1) del último valor dentro de una ventana móvil,
    usando solo datos pasados y presentes (sin mirar al futuro)."""

    def _f(x):
        last = x[-1]
        n = len(x) - 1
        if n <= 0:
            return np.nan
        return np.sum(x[:-1] < last) / n

    return series.rolling(window=window, min_periods=window).apply(_f, raw=True)


def indicators(df, atr_n, pct_contrac, stop_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = high - low
    atr_c = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_percentile = _rolling_percentile(atr_c, _PCTL_WINDOW)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_c"] = atr_c
    out["atr_percentile"] = atr_percentile
    out["close_up"] = (close > close.shift(1)).astype(float)
    return out


def generate_signals(df, atr_n, pct_contrac, stop_atr, hold_bars):
    ind = indicators(df, atr_n, pct_contrac, stop_atr, hold_bars)
    close = df["close"]
    atr_c = ind["atr_c"]
    atr_pctl = ind["atr_percentile"]
    close_prev = close.shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_idx = -1

    close_vals = close.values
    close_prev_vals = close_prev.values
    atr_c_vals = atr_c.values
    atr_pctl_vals = atr_pctl.values

    for i in range(n):
        if in_position:
            bars_since = i - entry_idx
            stop_hit = False
            if not np.isnan(entry_atr):
                stop_level = entry_price - stop_atr * entry_atr
                if close_vals[i] < stop_level:
                    stop_hit = True
            time_hit = bars_since >= hold_bars

            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_idx = -1
        else:
            c = close_vals[i]
            cp = close_prev_vals[i]
            pctl = atr_pctl_vals[i]
            a = atr_c_vals[i]

            if (
                not np.isnan(pctl)
                and not np.isnan(cp)
                and not np.isnan(a)
                and pctl < pct_contrac
                and c > cp
            ):
                entries.iloc[i] = True
                in_position = True
                entry_price = c
                entry_atr = a
                entry_idx = i

    return entries, exits