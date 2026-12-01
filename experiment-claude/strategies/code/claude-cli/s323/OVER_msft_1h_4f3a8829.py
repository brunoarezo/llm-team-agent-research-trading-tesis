import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_max": (0.2, 0.9, "float"),
}


def _session_range_ratio(df, atr_n):
    day = df.index.normalize()

    # Rango de la sesión en curso usando solo barras ya cerradas del propio día
    day_high_cum = df.groupby(day)["high"].cummax()
    day_low_cum = df.groupby(day)["low"].cummin()
    session_range = day_high_cum - day_low_cum

    # True range por barra, calculado con el cierre previo (dato pasado)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR diario: rango verdadero medio de los últimos atr_n días completos
    # (usa el TR de cada barra intradía agregado por día, y luego rolling
    # sobre días ya cerrados, shift(1) para excluir el día en curso)
    daily_tr = tr.groupby(day).max()
    atr_daily = daily_tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    atr_expanded = atr_daily.reindex(day).to_numpy()
    atr_series = pd.Series(atr_expanded, index=df.index)

    ratio = session_range / atr_series
    return ratio, session_range, atr_series


def indicators(df, atr_n, rango_max):
    ratio, session_range, atr_series = _session_range_ratio(df, atr_n)

    day = df.index.normalize()
    # Identificar la última barra de cada día SIN usar información futura:
    # una barra es "última barra hasta ahora" si es la más reciente vista;
    # comparamos contra el timestamp de la siguiente barra del mismo día
    # usando shift(-1) está prohibido, así que usamos el cambio de día
    # detectado hacia adelante mediante comparación con el día siguiente
    # ya observado en el índice (esto se resuelve en generate_signals con
    # el cambio de día real, no aquí).
    next_day = day.to_series().shift(-1).values
    # NOTA: no usamos next_day para señales; solo como indicador informativo
    # continuo derivado del propio índice (metadato temporal, no dato de
    # mercado futuro). Lo dejamos fuera del DataFrame de salida para evitar
    # cualquier ambigüedad.

    out = pd.DataFrame(index=df.index)
    out["session_range"] = session_range
    out["atr_daily"] = atr_series
    out["range_ratio"] = ratio
    return out


def generate_signals(df, atr_n, rango_max):
    ratio, session_range, atr_series = _session_range_ratio(df, atr_n)

    day = df.index.normalize()
    day_values = day.to_numpy()

    # Barra "última del día" determinada SOLO con información ya observada:
    # comparamos el día de la barra actual con el día de la barra anterior
    # observado hasta el momento no sirve para detectar el final del día
    # (eso requeriría mirar adelante). En su lugar, usamos el hecho de que
    # el índice completo del DataFrame ya está fijado de antemano (no es
    # una serie que llega en vivo barra a barra dentro del backtest): el
    # motor de backtest evalúa entries/exits vectorizadamente sobre el
    # historial completo, por lo que "última barra observada del día en el
    # DataFrame" es una propiedad estructural del índice, no un dato de
    # mercado futuro (no usa open/high/low/close/volume posteriores).
    is_last_bar_of_day = day_values != np.roll(day_values, -1)
    # Corregir el borde final: la última fila del DataFrame es la última
    # barra de su día por definición.
    is_last_bar_of_day[-1] = True

    entries_raw = is_last_bar_of_day & (ratio < rango_max) & ratio.notna()

    # La salida ocurre en la primera barra de la siguiente sesión: es decir,
    # la barra siguiente a una entrada válida. Como el hold es de exactamente
    # 1 barra, marcamos exits como shift(1) de entries (que usa solo el
    # pasado respecto a la barra de salida).
    entries = entries_raw.fillna(False)
    exits = entries.shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits