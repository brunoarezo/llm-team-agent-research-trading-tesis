import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),     # 0=lunes ... 4=viernes
    "umbral_ret": (0.0, 0.03, "float"),  # techo de retorno de la sesion previa para permitir la entrada
    "hold_dias": (1, 10, "int"),      # dias de cotizacion en la posicion
    "tp_atr": (0.5, 5.0, "float"),    # take profit en multiplos de ATR diario
    "atr_n": (5, 30, "int"),          # sesiones para el ATR diario
}


def _rasgos_diarios(df, atr_n):
    """Construye, a partir de las barras intradia, series DIARIAS causales:
    retorno de la sesion (ya cerrada) y ATR diario (ya cerrado), ambas
    desfasadas un dia para que representen solo informacion conocida antes
    de que abra la sesion en curso."""
    diario = df.resample("D").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }).dropna(subset=["open", "close"])

    ret_sesion = (diario["close"] - diario["open"]) / diario["open"]

    close_prev = diario["close"].shift(1)
    tr = pd.concat([
        diario["high"] - diario["low"],
        (diario["high"] - close_prev).abs(),
        (diario["low"] - close_prev).abs(),
    ], axis=1).max(axis=1)
    atr_diario = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Desfase de un dia: lo que "ya cerro" antes de la sesion actual.
    ret_prev_cerrado = ret_sesion.shift(1)
    atr_conocido = atr_diario.shift(1)
    return ret_prev_cerrado, atr_conocido


def _mapear_a_barras(serie_diaria, dias_por_barra):
    s = serie_diaria.reindex(dias_por_barra, method="ffill")
    s.index = dias_por_barra.index if hasattr(dias_por_barra, "index") else s.index
    return s


def indicators(df, dia_entrada, umbral_ret, hold_dias, tp_atr, atr_n):
    dias = pd.Series(df.index.normalize(), index=df.index)

    ret_prev_cerrado, atr_conocido = _rasgos_diarios(df, atr_n)

    ret_prev_map = ret_prev_cerrado.reindex(dias.values, method="ffill")
    ret_prev_map.index = df.index
    atr_map = atr_conocido.reindex(dias.values, method="ffill")
    atr_map.index = df.index

    primera_barra_dia = (dias != dias.shift(1)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_sesion_previa"] = ret_prev_map
    out["atr_diario"] = atr_map
    out["dia_semana"] = df.index.dayofweek
    out["primera_barra_dia"] = primera_barra_dia
    return out


def generate_signals(df, dia_entrada, umbral_ret, hold_dias, tp_atr, atr_n):
    ind = indicators(df, dia_entrada, umbral_ret, hold_dias, tp_atr, atr_n)

    dias = pd.Series(df.index.normalize(), index=df.index)
    day_id = pd.Series(pd.factorize(dias.values, sort=True)[0], index=df.index)

    # Ultima barra de cada sesion diaria: es un hecho estructural del
    # calendario de cotizacion (que barras pertenecen a que dia), no una
    # proyeccion de precios futuros.
    posicion = pd.Series(np.arange(len(df)), index=df.index)
    max_pos_dia = posicion.groupby(day_id).transform("max")
    ultima_barra_dia = (posicion == max_pos_dia)

    primera_barra_dia = ind["primera_barra_dia"].astype(bool)
    dia_semana = ind["dia_semana"]
    ret_sesion_previa = ind["ret_sesion_previa"]
    atr_diario = ind["atr_diario"]

    condicion_entrada = (
        primera_barra_dia
        & (dia_semana == dia_entrada)
        & ret_sesion_previa.notna()
        & (ret_sesion_previa < umbral_ret)
    )

    close = df["close"].values
    open_ = df["open"].values
    day_id_v = day_id.values
    ultima_barra_dia_v = ultima_barra_dia.values
    atr_v = atr_diario.values
    cond_v = condicion_entrada.values

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    precio_entrada = np.nan
    dia_id_entrada = -1
    atr_entrada = np.nan

    for i in range(n):
        if not en_posicion:
            if cond_v[i] and not math.isnan(atr_v[i]):
                en_posicion = True
                precio_entrada = open_[i]
                dia_id_entrada = day_id_v[i]
                atr_entrada = atr_v[i]
                entradas[i] = True
        else:
            ret_acumulado = (close[i] - precio_entrada) / precio_entrada
            take_profit = (
                atr_entrada > 0
                and not math.isnan(atr_entrada)
                and ret_acumulado > tp_atr * (atr_entrada / precio_entrada)
            )
            dias_transcurridos = day_id_v[i] - dia_id_entrada
            fin_hold = ultima_barra_dia_v[i] and dias_transcurridos >= hold_dias

            if take_profit or fin_hold:
                salidas[i] = True
                en_posicion = False
                precio_entrada = np.nan
                dia_id_entrada = -1
                atr_entrada = np.nan

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)
    return entradas, salidas