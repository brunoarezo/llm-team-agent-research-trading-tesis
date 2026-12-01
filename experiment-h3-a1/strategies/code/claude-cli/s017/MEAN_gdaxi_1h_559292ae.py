import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "p_posicion": (0.1, 0.5, "float"),
    "s_salida": (0.5, 4.0, "float"),
    "hold_barras": (4, 16, "int"),
}

HORA_DECISION = 16  # ultima hora completa de contado (16:00-17:00 CET)


def _calcular_series(df, n_sesiones, k_entrada, p_posicion, s_salida, hold_barras):
    dias = df.index.normalize()

    # Agregados de sesion usando solo barras del propio dia hasta la actual
    # (cummax/cummin son estrictamente acumulativos, nunca miran adelante).
    open_primera = df.groupby(dias)["open"].transform("first")
    max_high_sesion = df.groupby(dias)["high"].cummax()
    min_low_sesion = df.groupby(dias)["low"].cummin()

    ret_sesion = df["close"] / open_primera - 1.0
    rango_ohl = (max_high_sesion - min_low_sesion).replace(0.0, np.nan)
    posicion_cierre = (df["close"] - min_low_sesion) / rango_ohl

    es_decision = pd.Series(df.index.hour == HORA_DECISION, index=df.index)

    # Retorno de sesion definido solo en la barra de decision de cada dia.
    ret_sesion_final = ret_sesion.where(es_decision)
    ret_por_dia = ret_sesion_final.dropna()

    # Mediana de |ret_sesion| de las N sesiones YA CERRADAS: el rolling
    # incluiria la sesion actual, shift(1) la excluye explicitamente.
    rango_tipico_por_dia = (
        ret_por_dia.abs()
        .rolling(n_sesiones, min_periods=n_sesiones)
        .median()
        .shift(1)
    )

    # Se coloca el valor exactamente en la barra de decision correspondiente
    # y se propaga solo hacia barras posteriores (ffill), nunca hacia atras.
    rango_tipico = rango_tipico_por_dia.reindex(df.index).ffill()

    condicion_entrada = (
        es_decision
        & rango_tipico.notna()
        & (ret_sesion < -k_entrada * rango_tipico)
        & (posicion_cierre < p_posicion)
    )

    # La senal se conoce al cierre de la barra de decision; la orden se
    # ejecuta en la apertura de la barra siguiente (shift(1) = dato pasado).
    ejecucion = condicion_entrada.shift(1, fill_value=False)

    grupo = ejecucion.cumsum()
    barras_desde_entrada = df.groupby(grupo).cumcount()
    barras_desde_entrada = barras_desde_entrada.where(grupo > 0, -1)

    precio_entrada = df["open"].where(ejecucion).ffill()
    rango_tipico_entrada = rango_tipico.where(ejecucion).ffill()

    ret_acum = df["close"] / precio_entrada - 1.0

    en_ventana = (grupo > 0) & (barras_desde_entrada < hold_barras)
    exit_por_tiempo = en_ventana & (barras_desde_entrada == hold_barras - 1)
    exit_por_retorno = (
        en_ventana
        & rango_tipico_entrada.notna()
        & (ret_acum.abs() >= s_salida * rango_tipico_entrada)
    )

    salidas = exit_por_tiempo | exit_por_retorno

    return {
        "ret_sesion": ret_sesion,
        "posicion_cierre": posicion_cierre,
        "rango_tipico": rango_tipico,
        "ret_acumulado_trade": ret_acum.where(grupo > 0),
        "barras_desde_entrada": barras_desde_entrada.astype(float),
        "entradas": condicion_entrada,
        "salidas": salidas,
    }


def indicators(df, n_sesiones, k_entrada, p_posicion, s_salida, hold_barras):
    r = _calcular_series(df, n_sesiones, k_entrada, p_posicion, s_salida, hold_barras)
    return pd.DataFrame(
        {
            "ret_sesion": r["ret_sesion"],
            "posicion_cierre": r["posicion_cierre"],
            "rango_tipico": r["rango_tipico"],
            "ret_acumulado_trade": r["ret_acumulado_trade"],
            "barras_desde_entrada": r["barras_desde_entrada"],
        },
        index=df.index,
    )


def generate_signals(df, n_sesiones, k_entrada, p_posicion, s_salida, hold_barras):
    r = _calcular_series(df, n_sesiones, k_entrada, p_posicion, s_salida, hold_barras)
    entradas = r["entradas"].fillna(False).astype(bool)
    salidas = r["salidas"].fillna(False).astype(bool)
    return entradas, salidas