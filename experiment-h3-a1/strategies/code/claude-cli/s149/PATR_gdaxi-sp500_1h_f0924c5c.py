import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "senal_min": (0.1, 2.0, "float"),
    "captura_max": (0.1, 0.9, "float"),
    "stop_atr": (0.5, 5.0, "float"),
    "hora_entrada": (8, 11, "int"),
}

_HORA_CIERRE_DAX = 17   # cierre de la sesion de contado en Xetra (hora local CET)
_HORA_CIERRE_US = 22    # cierre aproximado de Wall Street en CET
_HORA_SALIDA = 13       # fin de la primera parte de la sesion europea, antes de la apertura US


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _series_diaria(df_a, df_b, atr_n, hora_entrada):
    dax = df_a.copy()
    dax["dia"] = dax.index.normalize()
    dax["hora"] = dax.index.hour
    dax["atr"] = _atr(dax, atr_n)

    sp = df_b.copy()
    sp["dia"] = sp.index.normalize()
    sp["hora"] = sp.index.hour

    sp_cierre_dax = sp.loc[sp["hora"] == _HORA_CIERRE_DAX].groupby("dia")["close"].last()
    sp_cierre_us = sp.loc[sp["hora"] == _HORA_CIERRE_US].groupby("dia")["close"].last()
    ret_us_dia = sp_cierre_us / sp_cierre_dax - 1.0

    dax_cierre_dax = dax.loc[dax["hora"] == _HORA_CIERRE_DAX].groupby("dia")["close"].last()
    dax_open_entrada = dax.loc[dax["hora"] == hora_entrada].groupby("dia")["open"].first()
    dax_close_entrada = dax.loc[dax["hora"] == hora_entrada].groupby("dia")["close"].first()
    dax_atr_entrada = dax.loc[dax["hora"] == hora_entrada].groupby("dia")["atr"].first()

    todos_los_dias = pd.DatetimeIndex(
        sorted(set(dax_cierre_dax.index) | set(ret_us_dia.index) | set(dax_open_entrada.index))
    )
    dax_cierre_dax_full = dax_cierre_dax.reindex(todos_los_dias)
    ret_us_full = ret_us_dia.reindex(todos_los_dias)

    # valores del dia anterior (t-1) alineados sobre la secuencia de dias operativos
    prev_cierre_dax = dax_cierre_dax_full.shift(1)
    prev_ret_us = ret_us_full.shift(1)

    dias_con_entrada = dax_open_entrada.index
    prev_cierre_dax_e = prev_cierre_dax.reindex(dias_con_entrada)
    prev_ret_us_e = prev_ret_us.reindex(dias_con_entrada)

    ret_gap = dax_open_entrada / prev_cierre_dax_e - 1.0
    atr_rel = dax_atr_entrada / dax_close_entrada

    diario = pd.DataFrame(
        {
            "ret_us": prev_ret_us_e,
            "ret_gap": ret_gap,
            "atr": dax_atr_entrada,
            "atr_rel": atr_rel,
        },
        index=dias_con_entrada,
    )
    return diario


def indicators(df_a, df_b, atr_n, senal_min, captura_max, stop_atr, hora_entrada):
    diario = _series_diaria(df_a, df_b, atr_n, hora_entrada)

    diario["senal_umbral"] = senal_min * diario["atr_rel"]
    diario["captura_umbral"] = captura_max * diario["ret_us"]
    diario["margen_senal"] = diario["ret_us"].abs() - diario["senal_umbral"]

    dias_barras = df_a.index.normalize()
    horas_barras = df_a.index.hour

    out = pd.DataFrame(index=df_a.index)
    for col in ["ret_us", "ret_gap", "atr", "atr_rel", "senal_umbral", "captura_umbral", "margen_senal"]:
        mapa = diario[col].to_dict()
        valores = np.array([mapa.get(d, np.nan) for d in dias_barras], dtype=float)
        valores[horas_barras != hora_entrada] = np.nan
        out[col] = valores

    return out


def generate_signals(df_a, df_b, atr_n, senal_min, captura_max, stop_atr, hora_entrada):
    ind = indicators(df_a, df_b, atr_n, senal_min, captura_max, stop_atr, hora_entrada)

    entrada_valida = (
        (ind["ret_us"] > 0)
        & (ind["ret_us"].abs() > ind["senal_umbral"])
        & (ind["ret_gap"] < ind["captura_umbral"])
    ).fillna(False).values

    n = len(df_a)
    horas = df_a.index.hour.values
    dias = df_a.index.normalize().values
    closes = df_a["close"].values
    atr_vals = ind["atr"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)

    en_posicion = False
    precio_entrada = np.nan
    atr_entrada = np.nan
    dia_entrada = None

    for i in range(n):
        if en_posicion:
            perdida = precio_entrada - closes[i]
            stop_saltado = perdida > stop_atr * atr_entrada
            fin_ventana = (horas[i] == _HORA_SALIDA) and (dias[i] == dia_entrada)
            cambio_de_dia = dias[i] != dia_entrada

            if stop_saltado or fin_ventana or cambio_de_dia:
                salidas_largo[i] = True
                en_posicion = False
                precio_entrada = np.nan
                atr_entrada = np.nan
                dia_entrada = None
                continue

        if (not en_posicion) and (horas[i] == hora_entrada) and entrada_valida[i]:
            entradas_largo[i] = True
            en_posicion = True
            precio_entrada = closes[i]
            atr_entrada = atr_vals[i]
            dia_entrada = dias[i]

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto