import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_dia": (-0.02, 0.02, "float"),
    "ventana_tendencia": (10, 100, "int"),
    "hold_barras": (0, 5, "int"),
}


def _dia_estructura(df):
    """
    Construye, de forma causal (sin usar barras futuras), la estructura de
    sesión necesaria para detectar la penúltima barra del día y las barras
    transcurridas desde la reapertura.
    """
    dia = pd.Series(df.index.date, index=df.index)

    # id de día: aumenta cada vez que cambia la fecha. shift(1) mira hacia
    # atrás (barra anterior), nunca hacia adelante -> causal.
    cambio_dia = dia.ne(dia.shift(1))
    cambio_dia.iloc[0] = True
    dia_id = cambio_dia.cumsum()

    # posicion dentro del dia (0 = primera barra de la sesion). cumcount solo
    # depende de las barras ya vistas de ese mismo dia -> causal.
    barras_desde_apertura = df.groupby(dia_id).cumcount()

    # tamaño de cada dia (numero de barras). Lo usamos SOLO desplazado un dia
    # hacia atras: el tamaño del dia anterior (ya cerrado) sirve como
    # estimador causal del tamaño esperado del dia actual. Nunca se usa el
    # tamaño del dia en curso (eso si seria mirar al futuro).
    tam_por_dia = df.groupby(dia_id).size()
    tam_dia_anterior = tam_por_dia.shift(1)
    tam_esperado = dia_id.map(tam_dia_anterior)

    # posicion estimada contando desde el final, usando el tamaño del dia
    # anterior como proxy del tamaño del dia actual.
    rank_desde_final_est = tam_esperado - 1 - barras_desde_apertura

    # apertura del propio dia (ya conocida desde la primera barra, que
    # siempre ocurre antes que cualquier otra barra del mismo dia).
    apertura_dia = df.groupby(dia_id)["open"].transform("first")

    return barras_desde_apertura, rank_desde_final_est, apertura_dia


def indicators(df, umbral_dia, ventana_tendencia, hold_barras):
    close = df["close"]

    barras_desde_apertura, rank_desde_final_est, apertura_dia = _dia_estructura(df)

    retorno_intradia = (close - apertura_dia) / apertura_dia
    media_tendencia = close.rolling(window=ventana_tendencia, min_periods=ventana_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["retorno_intradia"] = retorno_intradia
    out["media_tendencia"] = media_tendencia
    out["barras_desde_apertura"] = barras_desde_apertura.astype(float)
    out["rank_desde_final_est"] = rank_desde_final_est
    return out


def generate_signals(df, umbral_dia, ventana_tendencia, hold_barras):
    close = df["close"]

    barras_desde_apertura, rank_desde_final_est, apertura_dia = _dia_estructura(df)

    retorno_intradia = (close - apertura_dia) / apertura_dia
    media_tendencia = close.rolling(window=ventana_tendencia, min_periods=ventana_tendencia).mean()

    es_penultima = rank_desde_final_est == 1
    dia_plano_o_debil = retorno_intradia < umbral_dia
    tendencia_alcista = close > media_tendencia

    entradas = es_penultima & dia_plano_o_debil & tendencia_alcista
    entradas = entradas.fillna(False).astype(bool)

    # salida en la barra que ocurre `hold_barras` barras despues de la
    # reapertura (hold_barras=0 -> la propia primera barra del dia siguiente).
    salidas = barras_desde_apertura == hold_barras
    salidas = pd.Series(salidas.values, index=df.index).fillna(False).astype(bool)

    entradas = entradas.reindex(df.index, fill_value=False)
    salidas = salidas.reindex(df.index, fill_value=False)

    return entradas, salidas