import numpy as np
import pandas as pd

BARRAS_DIA = 6  # barras de 4h por dia de trading (24h / 4h)
ATR_N = 14      # periodo fijo para el ATR usado en el stop

PARAM_SPACE = {
    "choque_k": (1.0, 4.0, "float"),
    "vol_n": (10, 60, "int"),
    "ma_largo": (20, 150, "int"),
    "hold_max": (1, 10, "int"),
    "stop_k": (0.5, 4.0, "float"),
}


def _bar_position_in_day(df):
    # Posicion (1, 2, 3, ...) de la barra dentro de su dia de calendario.
    # groupby(...).cumcount() es un contador acumulado que solo usa el orden
    # ya visto de filas: en la barra t no depende de cuantas barras vendran
    # despues ese mismo dia, solo de las que ya pasaron. Es causal.
    dia = pd.Series(df.index, index=df.index).dt.normalize()
    pos = dia.groupby(dia).cumcount() + 1
    return pos


def indicators(df, choque_k, vol_n, ma_largo, hold_max, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_pos_dia = _bar_position_in_day(df)
    es_final_dia = (bar_pos_dia == BARRAS_DIA).astype(float)

    # Retorno logaritmico barra a barra y volatilidad rodante (rolling
    # estandar, ventana terminada en la barra actual).
    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(vol_n).std()

    # Close de la ultima barra "final de dia" ANTERIOR a la barra actual.
    # close.where(...) deja NaN fuera de las barras finales; shift(1) evita
    # tomar el propio cierre de la barra actual si esta es final; ffill solo
    # propaga hacia adelante valores ya conocidos (nunca bfill/interpolate).
    close_final = close.where(es_final_dia == 1.0)
    ancla_dia_anterior = close_final.shift(1).ffill()

    r_dia = np.log(close / ancla_dia_anterior)

    # Posicion del cierre dentro del rango de la propia barra (0=minimo).
    rango = (high - low).replace(0.0, np.nan)
    pos_en_rango = (close - low) / rango

    sma_largo = close.rolling(ma_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_N).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_pos_dia"] = bar_pos_dia.astype(float)
    out["es_final_dia"] = es_final_dia
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["ancla_dia_anterior"] = ancla_dia_anterior
    out["r_dia"] = r_dia
    out["pos_en_rango"] = pos_en_rango
    out["sma_largo"] = sma_largo
    out["atr"] = atr
    return out


def generate_signals(df, choque_k, vol_n, ma_largo, hold_max, stop_k):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, choque_k, vol_n, ma_largo, hold_max, stop_k)

    umbral_choque = -choque_k * ind["sigma"] * np.sqrt(BARRAS_DIA)

    cond_choque = ind["r_dia"] < umbral_choque
    cond_cierre_bajo = ind["pos_en_rango"] < 0.25
    cond_tendencia = close > ind["sma_largo"]
    cond_final_dia = ind["es_final_dia"] == 1.0

    entries = cond_final_dia & cond_choque & cond_cierre_bajo & cond_tendencia
    entries = entries.fillna(False)

    # Estado de la operacion abierta, construido de forma causal: se fija
    # en la barra de entrada y se propaga hacia adelante (ffill) usando
    # solo informacion ya conocida en ese momento.
    n = len(df)
    posiciones = np.arange(n)
    idx_entrada = pd.Series(
        np.where(entries.to_numpy(), posiciones, np.nan), index=df.index
    ).ffill()
    barras_desde_entrada = posiciones - idx_entrada.to_numpy()
    hay_entrada_previa = ~pd.isna(idx_entrada)

    ancla_entrada = ind["ancla_dia_anterior"].where(entries).ffill()
    low_entrada = low.where(entries).ffill()
    atr_entrada = ind["atr"].where(entries).ffill()
    stop_nivel = low_entrada - stop_k * atr_entrada

    salida_recuperacion = (close >= ancla_entrada) & hay_entrada_previa
    salida_tiempo = (barras_desde_entrada >= hold_max) & hay_entrada_previa
    salida_stop = (close < stop_nivel) & hay_entrada_previa

    exits = (salida_recuperacion | salida_tiempo | salida_stop).fillna(False)

    return entries, exits