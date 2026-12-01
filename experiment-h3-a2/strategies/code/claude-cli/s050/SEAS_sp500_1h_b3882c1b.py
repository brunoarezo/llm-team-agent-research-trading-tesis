import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (1, 8, "int"),
    "n_tendencia": (20, 400, "int"),
    "hold_max": (4, 48, "int"),
}

# Horas de mercado fijas (no son parámetros de optimización: son un hecho de
# calendario, no una condición que dependa de precios futuros).
_CLOSE_HOUR = 16   # cierre del contado (fin de sesión regular)
_OPEN_HOUR = 9     # reapertura del contado del día siguiente


def indicators(df, n_bars, n_tendencia, hold_max):
    close = df["close"]

    # Retorno acumulado de las últimas n_bars barras (presión de liquidación
    # de inventario hacia el cierre). Solo usa datos hasta la barra actual.
    ret_tramo_final = close / close.shift(n_bars) - 1.0

    # Media larga que define el régimen de fondo.
    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    dist_sma = close - sma_tendencia

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "ret_tramo_final": ret_tramo_final,
            "sma_tendencia": sma_tendencia,
            "dist_sma": dist_sma,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_bars, n_tendencia, hold_max):
    ind = indicators(df, n_bars, n_tendencia, hold_max)

    n = len(df)
    hour_arr = np.asarray(df.index.hour)
    ret_arr = np.asarray(ind["ret_tramo_final"], dtype=float)
    sma_arr = np.asarray(ind["sma_tendencia"], dtype=float)
    close_arr = np.asarray(df["close"], dtype=float)

    valid = ~np.isnan(ret_arr) & ~np.isnan(sma_arr)

    # (a) barra de cierre de sesión con presión de venta en el tramo final
    # (b) régimen alcista de largo plazo: close por encima de la media larga
    entry_raw = (
        (hour_arr == _CLOSE_HOUR)
        & valid
        & (ret_arr < 0.0)
        & (close_arr > sma_arr)
    )

    # Ventana de la reapertura del día siguiente (antes del próximo cierre)
    exit_window = (hour_arr >= _OPEN_HOUR) & (hour_arr < _CLOSE_HOUR)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_window[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and entry_raw[i]:
            entries_out[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits