import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Overnight premium en XAGUSD (4h): compra el tramo de cierre americano
# contra la reapertura asiática, filtrando por rango contenido en la sesión
# previa y tendencia alcista de fondo.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "close_hour": (0, 23, "int"),      # hora (UTC) del cierre del tramo americano líquido
    "range_mult": (0.3, 2.0, "float"), # rango contenido: TR de la barra < range_mult * ATR previo
    "atr_n": (5, 30, "int"),           # ventana del ATR
    "trend_n": (5, 60, "int"),         # ventana de la SMA de tendencia
    "hold_bars": (1, 8, "int"),        # nº de barras de 4h que se mantiene la posición
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, close_hour, range_mult, atr_n, trend_n, hold_bars):
    # Rango verdadero de cada barra (solo usa datos hasta la barra actual)
    tr = _true_range(df)

    # ATR "hasta la barra anterior": rolling mean terminado en i, desplazado
    # una barra más, de modo que en la fila i solo hay información de i-1 hacia atrás.
    atr_prev = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    # SMA de tendencia usando cierre actual y pasados (sin fuga de futuro)
    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    is_target_hour = (hour == float(close_hour)).astype(float)

    range_ratio = tr / atr_prev
    range_threshold = range_mult * atr_prev
    close_vs_sma = df["close"] - sma_trend

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["sma_trend"] = sma_trend
    out["hour"] = hour
    out["is_target_hour"] = is_target_hour
    out["range_ratio"] = range_ratio
    out["range_threshold"] = range_threshold
    out["close_vs_sma"] = close_vs_sma
    out["hold_bars_param"] = float(hold_bars)  # expuesto por trazabilidad del parámetro
    return out


def generate_signals(df, close_hour, range_mult, atr_n, trend_n, hold_bars):
    ind = indicators(df, close_hour, range_mult, atr_n, trend_n, hold_bars)

    right_hour = ind["hour"] == float(close_hour)
    contained_range = ind["true_range"] < ind["range_threshold"]
    uptrend = df["close"] > ind["sma_trend"]

    # Setup evaluado en la barra cerrada t (solo datos hasta t)
    setup = (right_hour & contained_range & uptrend).fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente (t+1)
    entry_signal = setup.shift(1).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    open_arr = df["open"].to_numpy()
    atr_prev_arr = ind["atr_prev"].to_numpy()
    entry_signal_arr = entry_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_index = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        # 1) evaluar salida de una posición ya abierta (con datos hasta la barra i)
        if in_position:
            bars_since_entry = i - entry_index
            stop_hit = False
            if not np.isnan(entry_atr):
                stop_level = entry_price - 1.5 * entry_atr
                stop_hit = close_arr[i] < stop_level
            time_exit = bars_since_entry >= hold_bars
            if stop_hit or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_index = -1
                entry_price = np.nan
                entry_atr = np.nan

        # 2) evaluar una nueva entrada (apertura de la barra i)
        if (not in_position) and entry_signal_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_index = i
            entry_price = open_arr[i]
            # ATR "hasta la barra anterior" usado en el setup de la barra i-1
            entry_atr = atr_prev_arr[i - 1] if i - 1 >= 0 else np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits