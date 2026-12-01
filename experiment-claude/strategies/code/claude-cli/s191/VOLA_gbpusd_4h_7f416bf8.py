import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_std": (5, 30, "int"),          # ventana para media/desv. típica de cierres (ancho de banda)
    "pct_squeeze": (5.0, 40.0, "float"),  # percentil inferior que define "compresión"
    "n_break": (5, 60, "int"),        # nº de barras previas para el máximo de ruptura
    "hold_max": (5, 60, "int"),       # nº máximo de barras en posición
    "pct_window": (100, 400, "int"),  # ventana histórica para calcular el percentil de w
}


def indicators(df, n_std, pct_squeeze, n_break, hold_max, pct_window):
    close = df["close"]
    high = df["high"]

    n_std = int(n_std)
    n_break = int(n_break)
    hold_max = int(hold_max)
    pct_window = int(pct_window)

    ma = close.rolling(n_std, min_periods=n_std).mean()
    std = close.rolling(n_std, min_periods=n_std).std()
    w = std / ma  # anchura relativa de banda (medida de volatilidad)

    # percentil (0-100) de cada valor de w dentro de su propia ventana histórica causal
    def _pct_rank(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return 100.0 * (valid <= last).mean()

    pct_rank = w.rolling(pct_window, min_periods=pct_window).apply(_pct_rank, raw=True)

    # nivel de ruptura: máximo de las n_break barras PREVIAS, excluyendo la actual
    breakout_level = high.rolling(n_break, min_periods=n_break).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["band_width"] = w
    out["band_width_pct_rank"] = pct_rank
    out["ma_close"] = ma
    out["breakout_level"] = breakout_level
    return out


def generate_signals(df, n_std, pct_squeeze, n_break, hold_max, pct_window):
    n_std = int(n_std)
    n_break = int(n_break)
    hold_max = int(hold_max)
    pct_window = int(pct_window)

    ind = indicators(
        df,
        n_std=n_std,
        pct_squeeze=pct_squeeze,
        n_break=n_break,
        hold_max=hold_max,
        pct_window=pct_window,
    )

    close = df["close"]
    ma = ind["ma_close"]
    breakout_level = ind["breakout_level"]
    pct_rank = ind["band_width_pct_rank"]

    # condición de compresión: la barra cerrada ANTERIOR estaba en el percentil bajo
    squeeze_prev = (pct_rank < pct_squeeze).shift(1)
    squeeze_prev = squeeze_prev.fillna(False).astype(bool)

    # condición de ruptura: el cierre actual supera el máximo de las n_break barras previas
    breakout_now = close > breakout_level
    breakout_now = breakout_now.fillna(False).astype(bool)

    raw_entry = (squeeze_prev & breakout_now).to_numpy()

    close_vals = close.to_numpy(dtype=float)
    ma_vals = ma.to_numpy(dtype=float)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_bar = i
        else:
            c = close_vals[i]
            m = ma_vals[i]
            cond_ma = (not np.isnan(c)) and (not np.isnan(m)) and (c < m)
            cond_hold = (i - entry_bar) >= hold_max
            if cond_ma or cond_hold:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits