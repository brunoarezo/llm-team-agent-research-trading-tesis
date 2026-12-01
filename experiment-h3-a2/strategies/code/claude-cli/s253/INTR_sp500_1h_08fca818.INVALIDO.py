import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "n_tendencia": (20, 100, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "hold_max": (4, 20, "int"),
}

# Horas fijas de la microestructura (GMT), no son parámetros libres porque
# están atadas al horario real del cierre de NY / apertura de Europa y no
# tiene sentido optimizarlas barra a barra.
HORA_CIERRE = 21
HORA_SALIDA = 8


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, n_atr, k_atr, n_tendencia, stop_atr, hold_max):
    atr = _atr(df, n_atr)
    # ATR de referencia: volatilidad "normal" conocida ANTES de la barra de
    # cierre, para no medir el desplazamiento contra sí mismo.
    atr_ref = atr.shift(1)

    bar_move = df["close"] - df["close"].shift(1)
    sma_tendencia = df["close"].rolling(n_tendencia, min_periods=n_tendencia).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_cierre = hora == HORA_CIERRE

    caida_desmedida = (bar_move < 0) & (bar_move.abs() > (k_atr * atr_ref))
    tendencia_alcista = df["close"] > sma_tendencia

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["bar_move"] = bar_move
    out["sma_tendencia"] = sma_tendencia
    out["hora"] = hora
    out["es_hora_cierre"] = es_hora_cierre.astype(int)
    out["caida_desmedida"] = caida_desmedida.astype(int)
    out["tendencia_alcista"] = tendencia_alcista.astype(int)
    out["stop_referencia"] = stop_atr * atr_ref
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_atr, k_atr, n_tendencia, stop_atr, hold_max):
    atr = _atr(df, n_atr)
    atr_ref = atr.shift(1)
    bar_move = df["close"] - df["close"].shift(1)
    sma_tendencia = df["close"].rolling(n_tendencia, min_periods=n_tendencia).mean()

    hora = df.index.hour
    es_hora_cierre = hora == HORA_CIERRE

    # Condiciones evaluadas SOBRE la barra de hora_cierre, ya cerrada:
    # (1) desplazamiento a la baja desproporcionado respecto a su propia
    #     volatilidad reciente (self-referencial evitado con atr_ref = ATR
    #     hasta la barra anterior);
    # (2) régimen alcista de fondo (cierre por encima de la SMA larga), de
    #     modo que no se contradiga con (1): (1) mide un shock de UNA barra,
    #     (2) mide la tendencia de las últimas n_tendencia barras, son
    #     escalas temporales distintas y compatibles.
    condicion_cierre = (
        es_hora_cierre
        & (bar_move < 0)
        & (bar_move.abs() > (k_atr * atr_ref))
        & (df["close"] > sma_tendencia)
    )
    condicion_cierre = condicion_cierre.fillna(False)

    # La entrada se dispara en la apertura de la barra SIGUIENTE a la barra
    # de hora_cierre que cumplió las condiciones.
    entrada_candidata = condicion_cierre.shift(1).fillna(False)

    n = len(df)
    open_vals = df["open"].values
    low_vals = df["low"].values
    atr_ref_vals = atr_ref.values
    hora_vals = hora.values
    entrada_candidata_vals = entrada_candidata.values

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    stop_nivel = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            toco_stop = (not math.isnan(stop_nivel)) and (low_vals[i] < stop_nivel)
            toco_hora_salida = hora_vals[i] == HORA_SALIDA
            toco_hold_max = barras_en_posicion >= hold_max

            if toco_stop or toco_hora_salida or toco_hold_max:
                salidas[i] = True
                en_posicion = False
                stop_nivel = np.nan
                barras_en_posicion = 0
                continue

        if (not en_posicion) and entrada_candidata_vals[i]:
            ref = atr_ref_vals[i]
            if not math.isnan(ref):
                entradas[i] = True
                en_posicion = True
                precio_entrada = open_vals[i]
                stop_nivel = precio_entrada - stop_atr * ref
                barras_en_posicion = 0

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)
    return entradas, salidas