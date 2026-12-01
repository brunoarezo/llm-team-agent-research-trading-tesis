import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 21, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 15, "int"),
    "median_n": (200, 800, "int"),
}


def _session_open_return(df):
    # Retorno desde la apertura de la sesión de efectivo (primera barra del día)
    # hasta el close de la barra actual, sin usar información futura.
    day = df.index.normalize()
    day_change = day.to_series(index=df.index).ne(pd.Series(day, index=df.index).shift(1))
    session_open = df["open"].where(day_change).ffill()
    ret = (df["close"] - session_open) / session_open
    return ret


def indicators(df, hora_entrada, atr_n, atr_mult, hold_max, median_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(median_n, min_periods=max(atr_n, median_n // 2)).median()

    session_ret = _session_open_return(df)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["session_ret"] = session_ret
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, atr_n, atr_mult, hold_max, median_n):
    ind = indicators(df, hora_entrada, atr_n, atr_mult, hold_max, median_n)

    hour = ind["hour"]
    session_ret = ind["session_ret"]
    atr = ind["atr"]
    atr_median = ind["atr_median"]

    is_entry_hour = hour == hora_entrada
    session_weak = session_ret < 0
    atr_ok = (atr <= atr_mult * atr_median) & atr_median.notna() & atr.notna()

    entries = (is_entry_hour & session_weak & atr_ok).fillna(False)

    # Detectar el cambio de día para identificar la primera barra de la
    # sesión siguiente (salida) y limitar el hold máximo en barras.
    day = pd.Series(df.index.normalize(), index=df.index)
    new_day = day.ne(day.shift(1))

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        exit_i = None
        limit = min(n - 1, i + hold_max)
        for j in range(i + 1, limit + 1):
            if new_day.iloc[j]:
                exit_i = j
                break
        if exit_i is None:
            exit_i = limit
        exits.iloc[exit_i] = True

    return entries, exits