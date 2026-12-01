import pandas as pd
import numpy as np

# Horas fijas de la sesión de caja de EE. UU. (hora del índice de las barras,
# se asume horario coherente con el huso de la sesión de contado).
SESSION_OPEN_HOUR = 9
SESSION_CLOSE_HOUR = 16

PARAM_SPACE = {
    "weak_pct": (0.05, 0.70, "float"),
    "pct_lookback": (60, 600, "int"),
    "exit_hour": (0, 6, "int"),
    "stop_atr_mult": (1.0, 5.0, "float"),
    "atr_len": (5, 50, "int"),
}


def _atr(df, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=atr_len, min_periods=atr_len).mean()


def indicators(df, weak_pct, pct_lookback, exit_hour, stop_atr_mult, atr_len):
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.normalize(), index=df.index)

    is_close_bar = (hour == SESSION_CLOSE_HOUR)
    is_open_bar = (hour == SESSION_OPEN_HOUR)

    # Close de la barra de apertura de sesión, propagado (causal, solo hacia
    # adelante en el tiempo) dentro del mismo día hasta la barra de cierre.
    open_bar_close = close.where(is_open_bar)
    open_bar_close_filled = open_bar_close.groupby(day).ffill()

    # Retorno de la sesión de caja, solo definido en la barra de cierre.
    session_ret = pd.Series(np.nan, index=df.index)
    valid = is_close_bar & open_bar_close_filled.notna()
    session_ret[valid] = close[valid] / open_bar_close_filled[valid] - 1.0

    # Serie "diaria" (solo valores en barras de cierre), en orden cronológico.
    daily_vals = session_ret[is_close_bar]
    # Excluir el valor del día actual del cálculo del percentil (shift(1)),
    # y usar solo los `pct_lookback` valores pasados.
    daily_vals_lagged = daily_vals.shift(1)
    min_p = max(10, pct_lookback // 4)
    threshold_daily = daily_vals_lagged.rolling(
        window=pct_lookback, min_periods=min_p
    ).quantile(weak_pct)

    # Llevar el umbral a la grilla completa de barras: exacto en la propia
    # barra de cierre, y propagado hacia adelante (causal) después de ella.
    threshold_full = threshold_daily.reindex(df.index).ffill()

    atr = _atr(df, atr_len)

    out = pd.DataFrame(
        {
            "session_ret": session_ret,
            "threshold": threshold_full,
            "atr": atr,
            "is_close_bar": is_close_bar.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, weak_pct, pct_lookback, exit_hour, stop_atr_mult, atr_len):
    ind = indicators(df, weak_pct, pct_lookback, exit_hour, stop_atr_mult, atr_len)
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    is_close_bar = (ind["is_close_bar"] == 1)

    is_weak = (ind["session_ret"] < 0) & (ind["session_ret"] < ind["threshold"])
    is_weak = is_weak.fillna(False)

    # Señal detectada en la propia barra de cierre de sesión.
    signal_at_close = (is_close_bar & is_weak)

    # Se entra en la apertura de la barra siguiente al cierre de caja.
    entries = signal_at_close.shift(1, fill_value=False)
    entries = entries.astype(bool)

    # Nivel de entrada y de ATR vigentes mientras la posición está abierta,
    # reconstruidos por propagación causal desde la última entrada.
    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()
    stop_level = entry_price - stop_atr_mult * entry_atr

    exit_time_cond = (hour == exit_hour)
    stop_cond = (close < stop_level)
    stop_cond = stop_cond.fillna(False)

    exits = (exit_time_cond | stop_cond).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits