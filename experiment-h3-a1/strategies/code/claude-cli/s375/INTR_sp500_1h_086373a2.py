import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 15, "int"),
    "umbral_ret": (0.001, 0.01, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "n_ref": (10, 60, "int"),
}


def _session_day_return_and_volacc(df, hora_entrada):
    """Calcula, barra a barra, el retorno acumulado del día desde el primer
    cierre de la sesión hasta el cierre de la barra ANTERIOR (ya cerrada),
    y el volumen acumulado del día hasta esa misma barra anterior."""
    day = df.index.normalize()
    first_close = df.groupby(day)["close"].transform("first")
    # retorno acumulado hasta la barra actual (incluyéndola)
    ret_acum_actual = df["close"] / first_close - 1.0
    # volumen acumulado del día hasta la barra actual (incluyéndola)
    vol_acum_actual = df.groupby(day)["volume"].cumsum()

    # Desplazamos una barra dentro de cada día para usar solo información
    # de la barra INMEDIATAMENTE ANTERIOR ya cerrada (sin mirar al futuro).
    ret_prev = ret_acum_actual.groupby(day).shift(1)
    vol_prev = vol_acum_actual.groupby(day).shift(1)

    return ret_prev, vol_prev


def indicators(df, hora_entrada, umbral_ret, vol_mult, n_ref):
    ret_prev, vol_prev = _session_day_return_and_volacc(df, hora_entrada)

    # Mediana histórica (solo pasado) del volumen acumulado-hasta-la-hora-previa
    # de los mismos n_ref días anteriores, calculada por hora del día para
    # comparar manzanas con manzanas (el acumulado depende de cuántas barras
    # han transcurrido).
    hour = df.index.hour
    vol_prev_series = pd.Series(vol_prev.values, index=df.index)
    vol_median_ref = (
        vol_prev_series.groupby(hour)
        .transform(lambda s: s.shift(1).rolling(n_ref, min_periods=max(3, n_ref // 3)).median())
    )

    out = pd.DataFrame(index=df.index)
    out["ret_prev_dia"] = ret_prev
    out["vol_acum_prev"] = vol_prev
    out["vol_mediana_ref"] = vol_median_ref
    out["vol_ratio"] = vol_prev / vol_median_ref
    out["hora"] = hour
    return out


def generate_signals(df, hora_entrada, umbral_ret, vol_mult, n_ref):
    ind = indicators(df, hora_entrada, umbral_ret, vol_mult, n_ref)

    hour = df.index.hour
    day = df.index.normalize()

    es_hora_entrada = hour == hora_entrada
    cond_direccion = ind["ret_prev_dia"] > umbral_ret
    cond_volumen = ind["vol_ratio"] > vol_mult

    entries = (es_hora_entrada & cond_direccion & cond_volumen).fillna(False)

    # Salida: última barra disponible de cada día (cierre de la sesión,
    # o la última barra existente si el calendario está truncado).
    last_bar_idx = df.groupby(day).tail(1).index
    exits = pd.Series(False, index=df.index)
    exits.loc[last_bar_idx] = True

    # Si la entrada y la salida cayeran en la misma barra, priorizamos
    # mantener la salida (no afecta a hora_entrada < última barra en la
    # práctica, pero evita abrir y cerrar en el mismo tick de forma inválida).
    entries = entries & ~exits

    return entries.astype(bool), exits.astype(bool)