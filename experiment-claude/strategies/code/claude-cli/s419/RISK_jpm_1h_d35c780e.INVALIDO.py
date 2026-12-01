import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_arrastre": (0.001, 0.012, "float"),
    "atr_dias": (3, 30, "int"),
    "pct_atr": (50, 95, "int"),
}


def _construir_bases(df, atr_dias, pct_atr):
    """Construye, sin usar información futura, las series intermedias:
    - fecha de cada barra
    - marca de primera barra de la sesión (causal: compara con la fecha de
      la barra ANTERIOR mediante shift(1), nunca hacia adelante)
    - marca de última barra de la sesión (basada únicamente en la hora de
      cierre de la propia barra: no depende de ninguna barra futura ni de
      conteos de barras del día, que sí requerirían conocer el futuro)
    - retorno de la sesión en curso desde su apertura hasta el cierre actual
    - percentil del rango verdadero diario medio, calculado exclusivamente
      con sesiones diarias YA COMPLETADAS (se desplaza un día hacia atrás)
    """
    fecha = df.index.normalize()
    fecha_anterior = pd.Series(fecha, index=df.index).shift(1)
    es_primera_barra_dia = (fecha_anterior.isna() | (fecha != fecha_anterior.values)).astype(float)

    # La última barra de la sesión regular se identifica por su propia hora
    # de cierre (conocimiento de calendario de mercado, disponible de
    # antemano), nunca comparando con la barra siguiente.
    es_ultima_barra_dia = (df.index.hour == 15).astype(float)

    # Apertura de la sesión en curso: precio de open de la primera barra del
    # día, propagado hacia adelante solo con información ya observada.
    open_dia = df["open"].where(es_primera_barra_dia > 0).ffill()
    retorno_sesion_en_curso = (df["close"] - open_dia) / open_dia

    # Rango verdadero diario, calculado sobre sesiones (días) completas.
    diario = pd.DataFrame({
        "high": df["high"].resample("D").max(),
        "low": df["low"].resample("D").min(),
        "close": df["close"].resample("D").last(),
    }).dropna()

    prev_close = diario["close"].shift(1)
    rango_verdadero = pd.concat([
        diario["high"] - diario["low"],
        (diario["high"] - prev_close).abs(),
        (diario["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_diario = rango_verdadero.rolling(atr_dias, min_periods=atr_dias).mean()

    def _percentil_actual(ventana):
        actual = ventana[-1]
        if np.isnan(actual):
            return np.nan
        return 100.0 * np.mean(ventana <= actual)

    atr_percentil = atr_diario.rolling(250, min_periods=max(atr_dias, 20)).apply(
        _percentil_actual, raw=True
    )

    # Se usa solo la última sesión YA COMPLETADA (desplazada un día) para
    # cualquier barra de la sesión en curso: cero contacto con el día actual.
    atr_percentil_prev = atr_percentil.shift(1)

    atr_percentil_mapeado = pd.Series(
        atr_percentil_prev.reindex(fecha).to_numpy(), index=df.index
    )

    return {
        "fecha": fecha,
        "es_primera_barra_dia": es_primera_barra_dia,
        "es_ultima_barra_dia": es_ultima_barra_dia,
        "open_dia": open_dia,
        "retorno_sesion_en_curso": retorno_sesion_en_curso,
        "atr_percentil": atr_percentil_mapeado,
    }


def indicators(df, umbral_arrastre, atr_dias, pct_atr):
    base = _construir_bases(df, atr_dias, pct_atr)

    cond_arrastre = (base["retorno_sesion_en_curso"] < -umbral_arrastre).astype(float)
    cond_atr_barato = (base["atr_percentil"] < pct_atr).astype(float)

    out = pd.DataFrame({
        "open_dia": base["open_dia"],
        "retorno_sesion_en_curso": base["retorno_sesion_en_curso"],
        "atr_percentil": base["atr_percentil"],
        "es_primera_barra_dia": base["es_primera_barra_dia"],
        "es_ultima_barra_dia": base["es_ultima_barra_dia"],
        "cond_arrastre": cond_arrastre,
        "cond_atr_barato": cond_atr_barato,
    }, index=df.index)

    return out


def generate_signals(df, umbral_arrastre, atr_dias, pct_atr):
    ind = indicators(df, umbral_arrastre, atr_dias, pct_atr)

    es_ultima = ind["es_ultima_barra_dia"] > 0
    es_primera = ind["es_primera_barra_dia"] > 0
    cond_arrastre = ind["cond_arrastre"] > 0
    cond_atr_barato = ind["cond_atr_barato"] > 0

    entries = es_ultima & cond_arrastre & cond_atr_barato
    exits = es_primera & (~es_ultima)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits