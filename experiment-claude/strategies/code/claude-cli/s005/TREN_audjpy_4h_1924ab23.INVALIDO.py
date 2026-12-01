import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Momentum de tendencia de medio plazo en AUD/JPY con filtro de fuerza de
# rango de 12 semanas (aprox. 60 barras en 4h) y reentrada tras retroceso
# somero a la media móvil corta.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "trend_ma_period": (60, 200, "int"),   # filtro de tendencia de fondo
    "range_period": (30, 100, "int"),      # ventana del rango (≈12 semanas en 4h → 60)
    "breakout_period": (2, 20, "int"),     # ventana de ruptura de continuación
    "pullback_period": (10, 40, "int"),    # media corta: gatillo de reentrada Y salida
    "exit_range_period": (10, 40, "int"),  # ventana del mínimo de salida
}


def indicators(df, trend_ma_period, range_period, breakout_period,
                pullback_period, exit_range_period):
    """Valores continuos intermedios, todos calculados solo con datos
    pasados y presentes (rolling trailing, sin center=True ni shift negativo)."""

    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma = close.rolling(trend_ma_period, min_periods=trend_ma_period).mean()

    range_high = high.rolling(range_period, min_periods=range_period).max()
    range_low = low.rolling(range_period, min_periods=range_period).min()
    span = (range_high - range_low).replace(0.0, np.nan)
    range_position = (close - range_low) / span  # 0 = suelo del rango, 1 = techo

    # máximo de las N barras PREVIAS (excluye la barra actual) para el gatillo
    # de ruptura de continuación
    breakout_level = high.rolling(breakout_period, min_periods=breakout_period).max().shift(1)

    pullback_ma = close.rolling(pullback_period, min_periods=pullback_period).mean()

    exit_low = low.rolling(exit_range_period, min_periods=exit_range_period).min()

    out = pd.DataFrame({
        "trend_ma": trend_ma,
        "range_high": range_high,
        "range_low": range_low,
        "range_position": range_position,
        "breakout_level": breakout_level,
        "pullback_ma": pullback_ma,
        "exit_low": exit_low,
    }, index=df.index)

    return out


def generate_signals(df, trend_ma_period, range_period, breakout_period,
                       pullback_period, exit_range_period):
    """Entradas: tendencia + fuerza de rango (tercio superior) + ruptura de
    continuación, exigiendo que desde la última entrada el precio haya
    tocado la media corta (retroceso somero) antes de volver a entrar.
    Salidas: cierre por debajo de la media corta O por debajo del mínimo
    reciente, lo que ocurra primero.

    La lógica se recorre secuencialmente porque la condición de reentrada
    depende del estado ("¿hubo un toque de la media desde la última
    entrada?"), pero cada paso usa exclusivamente datos de la barra actual
    o anteriores: no hay uso de información futura.
    """

    ind = indicators(df, trend_ma_period, range_period, breakout_period,
                      pullback_period, exit_range_period)

    close_v = df["close"].to_numpy()
    low_v = df["low"].to_numpy()

    trend_ma_v = ind["trend_ma"].to_numpy()
    range_pos_v = ind["range_position"].to_numpy()
    breakout_v = ind["breakout_level"].to_numpy()
    pullback_ma_v = ind["pullback_ma"].to_numpy()
    exit_low_v = ind["exit_low"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    # antes de la primera entrada no existe "última entrada": se permite
    # el primer disparo sin exigir retroceso previo.
    touched_since_entry = True
    upper_third = 2.0 / 3.0

    for i in range(n):
        if (np.isnan(trend_ma_v[i]) or np.isnan(range_pos_v[i]) or
                np.isnan(breakout_v[i]) or np.isnan(pullback_ma_v[i]) or
                np.isnan(exit_low_v[i])):
            continue

        # ¿la barra actual tocó la media corta? (mínimo por debajo o igual)
        if low_v[i] <= pullback_ma_v[i]:
            touched_since_entry = True

        if in_position:
            if close_v[i] < pullback_ma_v[i] or close_v[i] < exit_low_v[i]:
                exits_arr[i] = True
                in_position = False
        else:
            cond_trend = close_v[i] > trend_ma_v[i]
            cond_range = range_pos_v[i] >= upper_third
            cond_breakout = close_v[i] > breakout_v[i]
            if cond_trend and cond_range and cond_breakout and touched_since_entry:
                entries_arr[i] = True
                in_position = True
                touched_since_entry = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits