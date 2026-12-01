import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (18, 56, "int"),
    "q_frac": (0.3, 0.6, "float"),
    "p": (1, 3, "int"),
    "p_out": (2, 4, "int"),
}


def indicators(df, n, q_frac, p, p_out):
    w = max(1, round(n / 4))
    m = max(1, round(n / 2))

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango movil de w barras cerradas, ya desplazado para referirse a [t-w .. t-1]
    roll_high_w = high.rolling(window=w).max()
    roll_low_w = low.rolling(window=w).min()
    range_w = (roll_high_w - roll_low_w)
    range_prev = range_w.shift(1)  # R[t-1], calculado con barras hasta t-1

    # Cuantil q_frac de la distribucion de esos rangos sobre las n barras ya cerradas anteriores a t
    def rolling_quantile(s, window, q):
        return s.rolling(window=window).apply(lambda x: np.nanquantile(x, q), raw=True)

    range_quantile = rolling_quantile(range_prev, n, q_frac).shift(1)

    # p-esimo valor mas alto de close[t-n .. t-1]: orden descendente, posicion p (1-indexado)
    def nth_highest(x, p_):
        xs = np.sort(x)[::-1]
        idx = min(p_ - 1, len(xs) - 1)
        return xs[idx]

    def nth_lowest(x, p_):
        xs = np.sort(x)
        idx = min(p_ - 1, len(xs) - 1)
        return xs[idx]

    close_nth_high_n = close.rolling(window=n).apply(lambda x: nth_highest(x, p), raw=True).shift(1)
    close_nth_low_m = close.rolling(window=m).apply(lambda x: nth_lowest(x, p_out), raw=True).shift(1)

    out = pd.DataFrame(index=df.index)
    out["range_prev"] = range_prev
    out["range_quantile"] = range_quantile
    out["close_nth_high_n"] = close_nth_high_n
    out["close_nth_low_m"] = close_nth_low_m
    out["compressed"] = (range_prev < range_quantile).astype(float)
    out["breakout"] = (close > close_nth_high_n).astype(float)
    out["breakdown"] = (close < close_nth_low_m).astype(float)
    return out


def generate_signals(df, n, q_frac, p, p_out):
    ind = indicators(df, n, q_frac, p, p_out)

    is_midnight = df.index.hour == 0

    entry_signal = (ind["compressed"] == 1.0) & (ind["breakout"] == 1.0)
    entry_signal = entry_signal.fillna(False)

    # No se abre posicion en la barra de las 00:00: se descarta esa barra
    entry_signal = entry_signal & (~is_midnight)

    exit_signal_raw = (ind["breakdown"] == 1.0).fillna(False)

    cycle_budget = 6 * n

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    pending_exit = False

    entry_arr = entry_signal.values
    exit_raw_arr = exit_signal_raw.values
    midnight_arr = is_midnight

    for t in range(n_bars):
        if not in_position:
            if pending_exit:
                # salida diferida desde una señal en barra de las 00:00 previa
                exits.iloc[t] = True
                in_position = False
                pending_exit = False
                continue
            if entry_arr[t]:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
        else:
            if pending_exit:
                exits.iloc[t] = True
                in_position = False
                pending_exit = False
                continue

            bars_held = t - entry_idx
            cycle_expired = bars_held >= cycle_budget
            should_exit = exit_raw_arr[t] or cycle_expired

            if should_exit:
                if midnight_arr[t]:
                    # diferir la salida al cierre de la barra siguiente
                    pending_exit = True
                else:
                    exits.iloc[t] = True
                    in_position = False

    return entries, exits