import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.001, 0.02, "float"),
    "k_rango_apertura": (0.3, 3.0, "float"),
    "n_atr": (10, 250, "int"),
}


def indicators(df, umbral_gap, k_rango_apertura, n_atr):
    idx = df.index
    sesion = pd.Series(idx.date, index=idx)
    sesion_prev = sesion.shift(1)

    # Primera barra de la sesión: su fecha difiere de la barra anterior
    # (comparación hacia atrás, no usa información futura).
    es_primera_barra = (sesion != sesion_prev) & sesion_prev.notna()

    # Cierre de la última barra de la sesión previa = cierre de la barra
    # inmediatamente anterior (válido solo cuando es_primera_barra es True).
    close_prev = df["close"].shift(1)

    gap = df["open"] / close_prev - 1.0

    rango = df["high"] - df["low"]
    rango_seguro = rango.replace(0.0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango_seguro

    # ATR calculado solo con barras pasadas (shift(1) excluye la barra actual).
    atr = rango.shift(1).rolling(n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(
        {
            "gap": gap,
            "rango": rango,
            "pos_cierre": pos_cierre,
            "atr": atr,
            "close_prev_sesion": close_prev,
            "es_primera_barra": es_primera_barra.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral_gap, k_rango_apertura, n_atr):
    ind = indicators(df, umbral_gap, k_rango_apertura, n_atr)

    es_primera_barra = ind["es_primera_barra"].fillna(0).astype(bool)

    condicion_gap = ind["gap"] < -umbral_gap
    condicion_absorcion = ind["pos_cierre"] >= 0.5
    condicion_rango = ind["rango"] > (k_rango_apertura * ind["atr"])

    señal_barra_t = (
        es_primera_barra
        & condicion_gap
        & condicion_absorcion
        & condicion_rango
    ).fillna(False)

    idx = df.index
    fecha = pd.Series(idx.date, index=idx)
    fecha_prev = fecha.shift(1)
    misma_sesion_que_anterior = fecha == fecha_prev

    # Entrada en la apertura de la segunda barra de la sesión: la barra
    # siguiente a la señal, siempre que pertenezca a la misma sesión.
    entries = señal_barra_t.shift(1).fillna(False).astype(bool)
    entries = entries & misma_sesion_que_anterior

    # Niveles de referencia fijados en la barra de señal (t), propagados
    # hacia adelante (ffill solo usa información pasada) para evaluarlos
    # mientras la posición está abierta durante esa misma sesión.
    nivel_close_prev = ind["close_prev_sesion"].where(señal_barra_t).ffill()
    nivel_low_t = df["low"].where(señal_barra_t).ffill()

    fecha_entrada = fecha.where(entries).ffill()
    en_sesion_de_la_entrada = (fecha == fecha_entrada) & fecha_entrada.notna()

    # Última barra de la sesión, determinada por la hora propia de la barra
    # (nunca comparando con la barra siguiente, para no usar datos futuros).
    hora = pd.Series(idx.hour, index=idx)
    es_ultima_barra = hora >= 15

    recupera_cierre_previo = df["close"] >= nivel_close_prev
    rompe_low_apertura = df["close"] < nivel_low_t

    exits = (
        (es_ultima_barra | recupera_cierre_previo | rompe_low_apertura)
        & en_sesion_de_la_entrada
    ).fillna(False).astype(bool)

    entries = entries.fillna(False).astype(bool)

    return entries, exits