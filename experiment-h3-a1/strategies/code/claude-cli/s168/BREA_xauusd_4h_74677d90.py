import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: Continuación de ruptura de 60 barras (Donchian) en XAUUSD 4h
# con doble cierre de confirmación y actividad de volumen sostenida.
# Salida por trailing stop basado en ATR y por tiempo máximo en posición.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),   # longitud del canal de máximos (idea: ~60 barras)
    "vol_n": (10, 60, "int"),         # ventana larga de volumen medio de referencia
    "atr_n": (5, 30, "int"),          # ventana del ATR para el trailing stop
    "atr_mult": (1.0, 5.0, "float"),  # múltiplo de ATR para el trailing stop
    "hold_max": (10, 80, "int"),      # máximo de barras en posición (salida por tiempo)
}


def indicators(df, donchian_n, vol_n, atr_n, atr_mult, hold_max):
    """
    Devuelve los valores continuos intermedios usados por la estrategia:
      - donchian_upper: máximo de los 'donchian_n' cierres previos (excluye la barra actual)
      - breakout_strength: distancia relativa del cierre actual sobre el canal
      - vol_ma_short: volumen medio de las últimas 3 barras cerradas
      - vol_ma_long: volumen medio de las últimas 'vol_n' barras cerradas
      - vol_ratio: vol_ma_short / vol_ma_long (actividad sostenida vs. referencia)
      - atr: rango verdadero medio de 'atr_n' barras (causal)
    Todo se calcula únicamente con información disponible hasta la barra actual.
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian sobre CIERRES previos (excluye la barra t): shift(1) es causal,
    # solo mueve hacia adelante información ya conocida, nunca del futuro.
    donchian_upper = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    breakout_strength = close / donchian_upper - 1.0

    volume = df["volume"]
    vol_ma_short = volume.rolling(window=3, min_periods=3).mean()
    vol_ma_long = volume.rolling(window=vol_n, min_periods=vol_n).mean()
    vol_ratio = vol_ma_short / vol_ma_long

    # ATR clásico (Wilder-like usando media simple), causal: usa high/low de t y close de t-1.
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "breakout_strength": breakout_strength,
            "vol_ma_short": vol_ma_short,
            "vol_ma_long": vol_ma_long,
            "vol_ratio": vol_ratio,
            "atr": atr,
        },
        index=df.index,
    )
    # hold_max no genera una columna continua propia (solo controla la duración máxima
    # de la posición en generate_signals), pero se documenta aquí para que quede claro
    # que es un parámetro de la estrategia.
    out["hold_max_param"] = float(hold_max)
    return out


def generate_signals(df, donchian_n, vol_n, atr_n, atr_mult, hold_max):
    """
    entries: ruptura confirmada por dos cierres consecutivos por encima del canal
             de 'donchian_n' cierres previos, más actividad de volumen sostenida
             (media de 3 barras por encima de la media de 'vol_n' barras).
    exits:   trailing stop por ATR sobre el máximo de cierres alcanzado desde la
             entrada, o salida por tiempo tras 'hold_max' barras en posición.
    Todo el cálculo es secuencial y solo usa información de barras ya cerradas
    hasta el instante evaluado (sin look-ahead).
    """
    ind = indicators(df, donchian_n, vol_n, atr_n, atr_mult, hold_max)
    close = df["close"]
    n = len(df)

    donchian_upper = ind["donchian_upper"]
    vol_ratio = ind["vol_ratio"]
    atr = ind["atr"]

    # Condición de ruptura por barra (causal): cierre actual por encima del canal.
    breakout_t = close > donchian_upper
    # Confirmación: la barra anterior también rompió su propio canal (shift hacia
    # adelante de información ya conocida, no futura).
    breakout_tm1 = breakout_t.shift(1)

    vol_sustained = vol_ratio > 1.0

    entry_signal = (breakout_t & breakout_tm1 & vol_sustained).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar = -1
    highest_close = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    entry_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_bar = i
                highest_close = close_vals[i]
        else:
            c = close_vals[i]
            if c > highest_close:
                highest_close = c

            atr_val = atr_vals[i]
            bars_held = i - entry_bar

            time_exit = bars_held >= hold_max
            stop_exit = False
            if not np.isnan(atr_val):
                stop_level = highest_close - atr_mult * atr_val
                stop_exit = c < stop_level

            if stop_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_bar = -1
                highest_close = -np.inf

    return entries, exits