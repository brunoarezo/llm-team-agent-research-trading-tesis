import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_k": (1.0, 3.5, "float"),
    "trend_n": (20, 150, "int"),
    "stop_k": (0.5, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_n, rango_k, trend_n, stop_k, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero de la barra actual (usa high/low/close, todo conocido en t)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # atr_t = media de tr sobre atr_n barras hasta t-1 (excluye tr de la barra actual)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    atr_safe = atr.replace(0.0, np.nan)

    # Expansión de rango: cuánto excede tr_t al ATR previo
    range_expansion = tr / atr_safe

    # Posición del cierre dentro del rango de su propia barra (0 = low, 1 = high)
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # Mínimo de cierres en las atr_n barras ANTERIORES (no incluye la barra actual)
    local_min_prior = close.shift(1).rolling(atr_n, min_periods=atr_n).min()

    # Media móvil de largo plazo del cierre (nivel de referencia estructural)
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "range_expansion": range_expansion,
            "close_pos_in_range": close_pos_in_range,
            "local_min_prior": local_min_prior,
            "sma_trend": sma_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, rango_k, trend_n, stop_k, hold_bars):
    ind = indicators(df, atr_n, rango_k, trend_n, stop_k, hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # (1) expansión de rango
    cond_expansion = ind["range_expansion"] >= rango_k
    # (2) cierre de capitulación: en el tercio inferior del rango de su propia barra
    cond_capitulation_close = ind["close_pos_in_range"] <= (1.0 / 3.0)
    # (3) nuevo extremo local: cierre por debajo del mínimo de cierres previos
    cond_new_low = close < ind["local_min_prior"]
    # (4) filtro estructural: no comprar si el instrumento está por debajo de su
    # nivel de referencia de largo plazo (venta de margen, no tendencia de inventario)
    cond_trend_ok = close > ind["sma_trend"]

    signal = cond_expansion & cond_capitulation_close & cond_new_low & cond_trend_ok
    signal = signal.fillna(False).astype(bool)

    # Entrada en la APERTURA de la barra siguiente a la señal
    entries_candidate = signal.shift(1).fillna(False).astype(bool).to_numpy(dtype=bool)

    close_arr = close.to_numpy(dtype=float)
    high_arr = high.to_numpy(dtype=float)
    low_arr = low.to_numpy(dtype=float)
    atr_arr = ind["atr"].to_numpy(dtype=float)

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    signal_high = np.nan
    stop_level = np.nan

    for t in range(n):
        if in_position:
            bars_held += 1
            c = close_arr[t]
            take_profit = c >= signal_high
            stop_hit = c < stop_level
            time_exit = bars_held >= hold_bars
            if take_profit or stop_hit or time_exit:
                exits_out[t] = True
                in_position = False
        else:
            if entries_candidate[t]:
                sig_i = t - 1
                if sig_i >= 0 and not np.isnan(atr_arr[sig_i]):
                    stop_level = low_arr[sig_i] - stop_k * atr_arr[sig_i]
                    signal_high = high_arr[sig_i]
                    in_position = True
                    bars_held = 0
                    entries_out[t] = True
                # si el ATR de la barra de señal no existe todavía (arranque de
                # la serie), se descarta la entrada: no se puede fijar el stop

    entries = pd.Series(entries_out, index=df.index, dtype=bool)
    exits = pd.Series(exits_out, index=df.index, dtype=bool)

    return entries, exits