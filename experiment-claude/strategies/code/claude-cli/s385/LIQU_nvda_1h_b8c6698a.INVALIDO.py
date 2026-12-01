import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.2, 4.0, "float"),
    "vol_n": (5, 40, "int"),
    "sma_largo": (20, 100, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, vol_mult, vol_n, sma_largo, hold_bars):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # Mínimo de la sesión previa completa, fijado ANTES de que empiece la
    # sesión actual: se calcula por día calendario y se desplaza un día.
    day = df.index.normalize()
    daily_low = low.groupby(day).min()
    prev_day_low_by_day = daily_low.shift(1)
    prev_day_low = day.map(prev_day_low_by_day)
    prev_day_low = pd.Series(prev_day_low, index=df.index)

    # Volumen medio de las vol_n barras previas (excluye la barra actual
    # para que la comparación sea contra el pasado, no contra sí misma).
    avg_volume = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)
    vol_ratio = volume / avg_volume

    # Media móvil larga de tendencia (trailing, sin centrar).
    sma_largo_s = close.rolling(sma_largo, min_periods=sma_largo).mean()

    # Marca de última barra de la sesión regular, usando solo la hora de
    # la propia barra (horario de mercado conocido de antemano, no datos
    # futuros de precio).
    bar_time = pd.Series(df.index.time, index=df.index)
    session_close_time = bar_time.max()
    is_session_end = (bar_time == session_close_time).astype(float)

    out = pd.DataFrame(
        {
            "prev_day_low": prev_day_low,
            "avg_volume": avg_volume,
            "vol_ratio": vol_ratio,
            "sma_largo": sma_largo_s,
            "is_session_end": is_session_end,
            "low": low,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_mult, vol_n, sma_largo, hold_bars):
    ind = indicators(df, vol_mult, vol_n, sma_largo, hold_bars)

    swept_prev_low = ind["low"] < ind["prev_day_low"]
    reabsorbed = ind["close"] > ind["prev_day_low"]
    volume_spike = ind["vol_ratio"] > vol_mult
    uptrend_ok = ind["close"] > ind["sma_largo"]

    raw_entry = swept_prev_low & reabsorbed & volume_spike & uptrend_ok
    raw_entry = raw_entry.fillna(False)

    is_session_end = ind["is_session_end"].fillna(0).astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    idx = df.index
    raw_entry_vals = raw_entry.values
    session_end_vals = is_session_end.values

    for i in range(len(idx)):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars or session_end_vals[i]:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0
            # si la propia barra de entrada ya es cierre de sesión, se
            # cierra en la siguiente apertura de la sesión próxima.
            if session_end_vals[i]:
                # no se puede salir en la misma barra de entrada; se
                # mantiene y se cerrará con la condición normal más
                # adelante.
                pass

    return entries, exits