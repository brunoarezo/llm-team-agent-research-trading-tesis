import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (13, 23, "int"),      # hora (0-23) de la barra que cierra la sesión americana
    "hora_apertura": (6, 16, "int"),     # hora (0-23) de la barra que abre la sesión americana siguiente
    "atr_n": (5, 40, "int"),             # nº de días previos para la media del rango diario (ATR)
    "atr_mult": (0.5, 2.5, "float"),     # multiplicador de calma sobre esa media
    "ma_n": (10, 100, "int"),            # nº de días previos para la media móvil del cierre diario
}


def _daily_causal_stats(df, atr_n, ma_n):
    """
    Construye, para cada barra intradía, el rango diario "hasta ahora" (causal,
    vía cummax/cummin dentro del propio día) y dos estadísticos diarios -media
    de rango (ATR) y media móvil de cierre- calculados EXCLUSIVAMENTE con días
    anteriores al día de la barra (rolling + shift(1) a nivel diario, mapeado
    de vuelta al índice intradía). Así ninguna barra puede ver información de
    su propio día completo ni de días futuros.
    """
    day_key = pd.Series(df.index.normalize(), index=df.index)

    # Rango del día "hasta ahora": cummax/cummin dentro de cada día -> 100% causal,
    # en la barra de cierre coincide con el rango verdadero del día completo.
    day_high_so_far = df["high"].groupby(day_key).cummax()
    day_low_so_far = df["low"].groupby(day_key).cummin()
    day_range_so_far = day_high_so_far - day_low_so_far

    # Estadísticos a nivel diario, usando el día completo (esto es correcto
    # PORQUE luego se desplazan un día y solo se reasignan a días posteriores).
    daily_high = df["high"].groupby(day_key).max()
    daily_low = df["low"].groupby(day_key).min()
    daily_close = df["close"].groupby(day_key).last()
    daily_range = daily_high - daily_low

    # shift(1) a nivel DIARIO: el valor asignado al día D proviene solo de
    # días estrictamente anteriores a D.
    atr_avg_daily = daily_range.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)
    ma_close_daily = daily_close.rolling(window=ma_n, min_periods=ma_n).mean().shift(1)

    # Se mapea de vuelta al índice intradía: cada barra del día D recibe el
    # estadístico calculado con días < D, nunca con datos de D ni futuros.
    atr_avg_causal = day_key.map(atr_avg_daily)
    ma_close_causal = day_key.map(ma_close_daily)

    return day_range_so_far, atr_avg_causal, ma_close_causal


def indicators(df, hora_cierre, hora_apertura, atr_n, atr_mult, ma_n):
    day_range_so_far, atr_avg_causal, ma_close_causal = _daily_causal_stats(
        df, atr_n, ma_n
    )

    is_close_bar = (df.index.hour == hora_cierre).astype(float)
    is_open_bar = (df.index.hour == hora_apertura).astype(float)
    umbral_calma = atr_mult * atr_avg_causal

    out = pd.DataFrame(index=df.index)
    out["day_range_so_far"] = day_range_so_far
    out["atr_avg_causal"] = atr_avg_causal
    out["umbral_calma"] = umbral_calma
    out["ma_close_causal"] = ma_close_causal
    out["close"] = df["close"]
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    return out


def generate_signals(df, hora_cierre, hora_apertura, atr_n, atr_mult, ma_n):
    day_range_so_far, atr_avg_causal, ma_close_causal = _daily_causal_stats(
        df, atr_n, ma_n
    )

    is_close_bar = df.index.hour == hora_cierre
    is_open_bar = df.index.hour == hora_apertura

    calma = day_range_so_far < (atr_mult * atr_avg_causal)
    tendencia = df["close"] > ma_close_causal

    entries_raw = pd.Series(is_close_bar, index=df.index) & calma.fillna(False) & tendencia.fillna(False)

    # Salida: primera barra de apertura de la sesión siguiente, sin excepción,
    # con un tope de barras en vela por si nunca llega una barra de apertura
    # válida (dato faltante / hueco de calendario). Todo el cálculo es
    # secuencial (solo mira el pasado/presente de cada iteración), por lo que
    # no introduce información futura.
    hold_max_bars = 30  # tope de seguridad fijo, no es una palanca de la tesis

    n = len(df)
    entries_arr = entries_raw.to_numpy()
    open_arr = np.asarray(is_open_bar)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if open_arr[i] or bars_since_entry >= hold_max_bars:
                exits_arr[i] = True
                in_position = False
        if entries_arr[i] and not in_position:
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits