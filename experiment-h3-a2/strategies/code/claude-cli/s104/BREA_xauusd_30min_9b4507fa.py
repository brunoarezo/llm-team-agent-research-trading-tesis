import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "trend_ma": (20, 100, "int"),
    "atr_n": (7, 30, "int"),
    "trail_mult": (1.5, 5.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, break_n, trend_ma, atr_n, trail_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hh = high.rolling(break_n).max().shift(1)

    trend_sma = close.rolling(trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["hh"] = hh
    out["trend_sma"] = trend_sma
    out["atr"] = atr
    out["close_above_hh"] = close > hh
    out["close_above_trend"] = close > trend_sma
    return out


def generate_signals(df, break_n, trend_ma, atr_n, trail_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hh = high.rolling(break_n).max().shift(1)
    trend_sma = close.rolling(trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condición de disparo en la barra t (usando solo datos hasta t):
    # ruptura confirmada al cierre + estructura alcista.
    trigger = (close > hh) & (close > trend_sma) & hh.notna() & trend_sma.notna()

    # Persistencia: close[t+1] > hh[t] y close[t+2] > hh[t].
    # En la barra t+2 podemos evaluar esto usando close actual y el
    # close/hh de las dos barras anteriores (t = actual - 2), sin mirar
    # al futuro: todo lo que se usa ya cerró.
    hh_t_minus2 = hh.shift(2)
    trigger_t_minus2 = trigger.shift(2)
    persist_1 = close.shift(1) > hh_t_minus2  # close[t+1] > hh[t]
    persist_2 = close > hh_t_minus2           # close[t+2] > hh[t]

    entry_signal = (
        trigger_t_minus2.fillna(False)
        & persist_1.fillna(False)
        & persist_2.fillna(False)
    )

    in_position = False
    entry_idx = -1
    peak_close = -np.inf

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    close_vals = close.values
    trend_vals = trend_sma.values
    atr_vals = atr.values
    entry_signal_vals = entry_signal.values

    for i in range(n):
        if in_position:
            peak_close = max(peak_close, close_vals[i])

            atr_i = atr_vals[i]
            trail_stop = (
                peak_close - trail_mult * atr_i
                if not np.isnan(atr_i)
                else -np.inf
            )

            bars_held = i - entry_idx

            exit_cond = False
            if close_vals[i] < trail_stop:
                exit_cond = True
            elif bars_held >= hold_max:
                exit_cond = True
            elif not np.isnan(trend_vals[i]) and close_vals[i] < trend_vals[i]:
                exit_cond = True

            if exit_cond:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                peak_close = -np.inf
        else:
            if entry_signal_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                peak_close = close_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits