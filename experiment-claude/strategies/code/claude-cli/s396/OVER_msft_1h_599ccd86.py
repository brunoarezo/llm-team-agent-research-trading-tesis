import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (1, 5, "int"),
    "umbral_debilidad": (-0.03, 0.08, "float"),
    "hold_barras": (1, 6, "int"),
}


def _session_structure(df):
    """
    Construye, de forma estrictamente causal, la posición de cada barra
    dentro de su sesión (contada desde el inicio) y una estimación de
    cuántas barras tendrá la sesión en curso, basada ÚNICAMENTE en la
    longitud de la sesión anterior (ya completada). Nunca se usa el total
    de barras de la sesión en curso (eso requeriría conocer el futuro).
    """
    dates = pd.Series(df.index.date, index=df.index)

    # Posición dentro de la sesión actual, contando solo barras ya vistas
    # (1 = primera barra de la sesión, 2 = segunda, ...). Esto es causal:
    # en cada punto solo cuenta barras pasadas y la actual.
    pos_en_sesion = dates.groupby(dates).cumcount() + 1
    pos_en_sesion = pos_en_sesion.astype(float)

    # Tamaño final de cada sesión, conocido solo una vez que la sesión
    # terminó. Para usarlo sin fuga de información lo desplazamos una
    # sesión hacia adelante: así, en la sesión de "hoy" solo disponemos
    # del tamaño de la sesión de "ayer" (ya cerrada).
    tam_sesion = dates.groupby(dates).transform("size")
    tam_por_fecha = tam_sesion.groupby(dates).first()  # una fila por fecha
    tam_sesion_prev = tam_por_fecha.shift(1)  # tamaño de la sesión anterior
    tam_sesion_prev_barra = dates.map(tam_sesion_prev)

    # Abertura de la sesión en curso: el primer open visto en la sesión.
    # Es causal porque la primera barra de la sesión siempre ocurre antes
    # (en el tiempo) que cualquier otra barra de esa misma sesión.
    open_sesion = df.groupby(dates)["open"].transform("first")

    return pos_en_sesion, tam_sesion_prev_barra, open_sesion


def indicators(df, hora_entrada, umbral_debilidad, hold_barras):
    pos_en_sesion, tam_sesion_prev, open_sesion = _session_structure(df)

    # Posición estimada "desde el final", usando como referencia el
    # tamaño de la sesión ANTERIOR (ya conocida). No usa información de
    # la sesión en curso que todavía no haya ocurrido.
    pos_desde_fin_est = tam_sesion_prev - pos_en_sesion + 1

    # Retorno acumulado de la sesión en curso hasta la barra actual,
    # usando solo el open de la propia sesión (ya conocido) y el close
    # actual (la barra ya cerrada).
    retorno_sesion = df["close"] / open_sesion - 1.0

    out = pd.DataFrame(index=df.index)
    out["pos_en_sesion"] = pos_en_sesion
    out["tam_sesion_prev"] = tam_sesion_prev
    out["pos_desde_fin_est"] = pos_desde_fin_est
    out["open_sesion"] = open_sesion
    out["retorno_sesion"] = retorno_sesion
    return out


def generate_signals(df, hora_entrada, umbral_debilidad, hold_barras):
    ind = indicators(df, hora_entrada, umbral_debilidad, hold_barras)

    es_tramo_final = ind["pos_desde_fin_est"] == hora_entrada
    sesion_valida = ind["tam_sesion_prev"].notna()
    debilidad_ok = ind["retorno_sesion"] < umbral_debilidad

    entries = es_tramo_final & sesion_valida & debilidad_ok
    entries = entries.fillna(False)

    # Salida: barra número hold_barras contada desde el inicio de CADA
    # sesión. El motor de backtest empareja cada entrada con la primera
    # señal de salida posterior a ella, que caerá en la sesión siguiente.
    exits = ind["pos_en_sesion"] == hold_barras
    exits = exits.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits