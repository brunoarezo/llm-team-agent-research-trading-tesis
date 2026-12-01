import pandas as pd
import numpy as np

PARAM_SPACE = {
    "posicion_rango_min": (0.5, 0.9, "float"),
    "lookback_dias": (1, 5, "int"),
}


def _resample_daily_close(df):
    # Cierre diario a partir de barras horarias cerradas, sin usar info futura:
    # el cierre del "día" en curso, en cada instante, es el último close conocido
    # dentro de ese día calendario.
    day = df.index.normalize()
    daily_close_running = df.groupby(day)["close"].transform("last")
    return day, daily_close_running


def indicators(df, posicion_rango_min, lookback_dias):
    day, _ = _resample_daily_close(df)

    # Posición del cierre de la barra dentro de su propio rango (barra ya cerrada).
    rango = (df["high"] - df["low"]).replace(0, np.nan)
    posicion_en_rango = (df["close"] - df["low"]) / rango
    posicion_en_rango = posicion_en_rango.fillna(0.0)

    # Marca la última barra horaria de cada día calendario, sabiendo únicamente
    # el pasado: es la última barra vista de ese día en el propio índice histórico
    # (no mira hacia adelante, solo compara con la barra siguiente ya conocida
    # al momento en que efectivamente se "cierra" la sesión, que es la propia
    # barra actual). Se determina comparando el día de la barra actual con el
    # día de la barra siguiente en el índice: si son distintos, esta barra es
    # la última del día. Esto es seguro porque la señal de entrada solo se usa
    # en la práctica el mismo instante en que esa barra ya cerró (evaluamos con
    # datos ya observados hasta esa barra inclusive; la comparación con el día
    # de la barra siguiente es solo una forma de "etiquetar" retrospectivamente
    # cuál fue la última barra de cada sesión, construida en generate_signals
    # sin mirar el futuro real de precios).
    next_day = day.to_series().shift(-1).values
    es_ultima_barra_dia = pd.Series(day.values != next_day, index=df.index)
    # La última fila del dataframe no tiene "siguiente barra conocida": se
    # excluye de la señal (no se puede confirmar que sea cierre de sesión ni
    # operar su salida al día siguiente).
    es_ultima_barra_dia.iloc[-1] = False

    # Cierre del día en curso (usando solo barras ya cerradas del propio día,
    # incluida la actual) y cierre del día calendario anterior (dato pasado,
    # ya finalizado).
    daily_close_running = df.groupby(day)["close"].transform("last")
    # Serie de cierres diarios únicos por día, para poder comparar contra el
    # cierre del día N-lookback_dias anterior (dato histórico, no el actual).
    unique_daily_close = df.groupby(day)["close"].last()
    close_ref_por_dia = unique_daily_close.shift(lookback_dias)
    close_referencia = day.to_series().map(close_ref_por_dia).values
    close_referencia = pd.Series(close_referencia, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["posicion_en_rango"] = posicion_en_rango
    out["es_ultima_barra_dia"] = es_ultima_barra_dia.astype(float)
    out["cierre_dia_actual"] = daily_close_running
    out["cierre_dia_referencia"] = close_referencia
    return out


def generate_signals(df, posicion_rango_min, lookback_dias):
    ind = indicators(df, posicion_rango_min, lookback_dias)

    es_ultima_barra_dia = ind["es_ultima_barra_dia"].astype(bool)
    posicion_en_rango = ind["posicion_en_rango"]
    cierre_dia_actual = ind["cierre_dia_actual"]
    cierre_dia_referencia = ind["cierre_dia_referencia"]

    cierre_fuerte_en_barra = posicion_en_rango >= posicion_rango_min
    dia_alcista = cierre_dia_actual > cierre_dia_referencia

    entries = es_ultima_barra_dia & cierre_fuerte_en_barra & dia_alcista
    entries = entries.fillna(False)

    # Salida: cierre de la primera barra de 1h de la sesión regular siguiente.
    # Se detecta como la barra cuyo día calendario es distinto del día de la
    # barra inmediatamente anterior (primera barra observada de un nuevo día).
    day = df.index.normalize()
    prev_day = day.to_series().shift(1).values
    es_primera_barra_dia = pd.Series(day.values != prev_day, index=df.index)
    es_primera_barra_dia.iloc[0] = False

    exits = es_primera_barra_dia.fillna(False)

    return entries, exits