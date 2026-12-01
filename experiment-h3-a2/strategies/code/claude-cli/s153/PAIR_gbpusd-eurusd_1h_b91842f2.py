import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 60, "int"),          # ventana de retorno (barras) para normalizar cada pata
    "atr_n": (5, 50, "int"),      # ventana del ATR usado para normalizar cada retorno
    "d_entry": (0.2, 3.0, "float"),  # umbral de dislocación del spread normalizado
    "hold_max": (5, 100, "int"),  # nro. máximo de barras en posición antes de forzar salida
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _atr(df, atr_n):
    tr = _true_range(df)
    return tr.rolling(window=atr_n, min_periods=atr_n).mean()


def _norm_return(df, n, atr_n):
    close = df["close"]
    atr = _atr(df, atr_n)
    ret = close - close.shift(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ret / atr
    r = r.replace([np.inf, -np.inf], np.nan)
    return r


def indicators(df_a, df_b, n, atr_n, d_entry, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()

    r_a = _norm_return(df_a, n, atr_n).reindex(idx)
    r_b = _norm_return(df_b, n, atr_n).reindex(idx)
    d = r_a - r_b
    d_prev = d.shift(1)

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["d_prev"] = d_prev
    out["d_entry_thr"] = float(d_entry)
    return out


def generate_signals(df_a, df_b, n, atr_n, d_entry, hold_max):
    ind = indicators(df_a, df_b, n, atr_n, d_entry, hold_max)
    idx = ind.index
    d = ind["d"].to_numpy()
    d_prev = ind["d_prev"].to_numpy()
    m = len(idx)

    entries_long = np.zeros(m, dtype=bool)
    exits_long = np.zeros(m, dtype=bool)
    entries_short = np.zeros(m, dtype=bool)
    exits_short = np.zeros(m, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for t in range(m):
        dt = d[t]
        dp = d_prev[t]

        if np.isnan(dt):
            continue

        if position == 0:
            if dt < -d_entry:
                entries_long[t] = True
                position = 1
                entry_bar = t
            elif dt > d_entry:
                entries_short[t] = True
                position = -1
                entry_bar = t

        elif position == 1:
            crossed_up = (not np.isnan(dp)) and (dp <= 0.0) and (dt > 0.0)
            timed_out = (t - entry_bar) >= hold_max
            if crossed_up or timed_out:
                exits_long[t] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            crossed_down = (not np.isnan(dp)) and (dp >= 0.0) and (dt < 0.0)
            timed_out = (t - entry_bar) >= hold_max
            if crossed_down or timed_out:
                exits_short[t] = True
                position = 0
                entry_bar = -1

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short