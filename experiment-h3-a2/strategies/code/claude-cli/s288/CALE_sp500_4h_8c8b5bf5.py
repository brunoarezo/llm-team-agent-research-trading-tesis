import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_giro_mes": (25, 29, "int"),
    "hold_barras": (6, 60, "int"),
    "barras_filtro": (1, 10, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, dia_giro_mes, hold_barras, barras_filtro, stop_atr, atr_n):
    idx = df.index
    dias = pd.Series(idx.day, index=idx)
    dias_en_mes = pd.Series(idx.days_in_month, index=idx)

    es_giro_mes = dias >= dia_giro_mes
    es_mitad_mes = (dias >= 13) & (dias <= 15)
    ventana_flujo = (es_giro_mes | es_mitad_mes).astype(float)

    ret_prev = df["close"].pct_change(barras_filtro)

    atr = _atr(df, atr_n)

    out = pd.DataFrame(index=idx)
    out["dia_mes"] = dias.astype(float)
    out["dias_en_mes"] = dias_en_mes.astype(float)
    out["ventana_flujo"] = ventana_flujo
    out["retorno_prev"] = ret_prev
    out["atr"] = atr
    return out


def generate_signals(df, dia_giro_mes, hold_barras, barras_filtro, stop_atr, atr_n):
    ind = indicators(df, dia_giro_mes, hold_barras, barras_filtro, stop_atr, atr_n)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ventana_flujo = ind["ventana_flujo"].values.astype(bool)
    retorno_prev = ind["retorno_prev"].values
    atr_vals = ind["atr"].values
    close_vals = df["close"].values
    low_vals = df["low"].values

    en_posicion = False
    barras_desde_entrada = 0
    precio_entrada = 0.0
    en_ventana_actual = False
    stop_nivel = -np.inf

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            salir_por_tiempo = barras_desde_entrada >= hold_barras
            salir_por_stop = low_vals[i] <= stop_nivel
            if salir_por_tiempo or salir_por_stop:
                exits.iloc[i] = True
                en_posicion = False
                barras_desde_entrada = 0
                stop_nivel = -np.inf

        if ventana_flujo[i]:
            if not en_ventana_actual and not en_posicion:
                filtro_ok = True
                if not np.isnan(retorno_prev[i]):
                    filtro_ok = retorno_prev[i] < 0.0
                else:
                    filtro_ok = False

                if filtro_ok:
                    entries.iloc[i] = True
                    en_posicion = True
                    barras_desde_entrada = 0
                    precio_entrada = close_vals[i]
                    if not np.isnan(atr_vals[i]):
                        stop_nivel = precio_entrada - stop_atr * atr_vals[i]
                    else:
                        stop_nivel = -np.inf
            en_ventana_actual = True
        else:
            en_ventana_actual = False

    return entries, exits