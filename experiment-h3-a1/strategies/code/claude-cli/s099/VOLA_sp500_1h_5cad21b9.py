import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_win": (1, 4, "int"),     # nº de barras horarias antes del cierre de la sesión US que definen la "ventana de cierre"
    "atr_n": (5, 30, "int"),        # periodo del ATR usado para normalizar la debilidad del día y para el stop
    "k": (0.3, 2.5, "float"),       # umbral de debilidad intradía (en unidades de ATR) y multiplicador del stop
    "ma_fast": (5, 50, "int"),      # media móvil rápida de referencia de tendencia intradía
    "hold_bars": (2, 12, "int"),    # nº de barras que se mantiene la posición como máximo
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _prev_day_close(df):
    # Cierre del día calendario anterior, reindexado a cada barra intradía del día
    # actual. Es información ya conocida al abrir el día -> no hay lookahead.
    day_index = df.index.normalize()
    daily_close = df["close"].groupby(day_index).last()
    prev_daily_close = daily_close.shift(1)
    return pd.Series(day_index.map(prev_daily_close), index=df.index)


def _closing_window(df, close_win):
    # Convención: las barras horarias están etiquetadas por su hora de apertura y
    # la sesión de contado de EE.UU. cierra a las 16:00 (hora del índice), con
    # barras 9,10,...,15. La ventana de cierre son las últimas `close_win` barras
    # de esa sesión. Solo depende de la hora de la propia barra -> sin lookahead.
    hour = df.index.hour
    close_hour = 16
    session_start_hour = close_hour - 7  # ~9 (aprox. apertura de la sesión de contado)
    lo = max(session_start_hour, close_hour - close_win)
    in_win = (hour >= lo) & (hour <= close_hour - 1)
    return pd.Series(in_win, index=df.index)


def indicators(df, close_win, atr_n, k, ma_fast, hold_bars):
    atr = _atr(df, atr_n)
    prev_close = _prev_day_close(df)
    day_return_norm = (df["close"] - prev_close) / atr.replace(0, np.nan)
    ma_fast_s = df["close"].rolling(ma_fast, min_periods=ma_fast).mean()
    in_window = _closing_window(df, close_win)

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_day_close": prev_close,
            "day_return_norm": day_return_norm,
            "ma_fast": ma_fast_s,
            "in_closing_window": in_window.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_win, atr_n, k, ma_fast, hold_bars):
    ind = indicators(df, close_win, atr_n, k, ma_fast, hold_bars)

    close = df["close"].values
    atr = ind["atr"].values
    day_return_norm = ind["day_return_norm"].values
    ma_fast_v = ind["ma_fast"].values
    in_window = ind["in_closing_window"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = (
        ~np.isnan(atr)
        & ~np.isnan(day_return_norm)
        & ~np.isnan(ma_fast_v)
    )

    entry_cond = (
        in_window
        & valid
        & (day_return_norm < -k)
        & (close < ma_fast_v)
    )

    in_pos = False
    entry_idx = -1
    entry_price = 0.0

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            stop_level = entry_price - k * atr[i] if not np.isnan(atr[i]) else -np.inf
            timed_out = bars_held >= hold_bars
            trend_recovered = (not np.isnan(ma_fast_v[i])) and (close[i] > ma_fast_v[i])
            stopped_out = close[i] < stop_level
            if timed_out or trend_recovered or stopped_out:
                exits[i] = True
                in_pos = False
                entry_idx = -1
                entry_price = 0.0
        else:
            if entry_cond[i]:
                entries[i] = True
                in_pos = True
                entry_idx = i
                entry_price = close[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s