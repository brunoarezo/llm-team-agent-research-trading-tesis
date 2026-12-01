import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (12, 22, "int"),
    "debil_bars": (3, 24, "int"),
    "sigma_n": (20, 100, "int"),
    "k_sigma": (0.2, 2.5, "float"),
    "stop_sigma": (1.0, 6.0, "float"),
}


def indicators(df, hora_cierre, debil_bars, sigma_n, k_sigma, stop_sigma):
    close = df["close"]
    ret1 = close.pct_change()

    dow = df.index.dayofweek  # lunes=0 ... viernes=4, sabado=5, domingo=6
    hour = df.index.hour

    es_viernes = pd.Series(dow == 4, index=df.index)
    es_hora_cierre = pd.Series(hour == hora_cierre, index=df.index)
    barra_cierre_viernes = es_viernes & es_hora_cierre

    es_lunes = pd.Series(dow == 0, index=df.index)
    hora_reapertura_lunes = es_lunes & pd.Series(hour >= hora_cierre, index=df.index)

    ret_acumulado_debil = close.pct_change(periods=debil_bars)
    sigma_ret = ret1.rolling(window=sigma_n, min_periods=sigma_n).std()

    umbral_debilidad = -k_sigma * sigma_ret
    condicion_debilidad = ret_acumulado_debil < umbral_debilidad

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["ret_acumulado_debil"] = ret_acumulado_debil
    out["sigma_ret"] = sigma_ret
    out["umbral_debilidad"] = umbral_debilidad
    out["condicion_debilidad"] = condicion_debilidad.astype(float)
    out["barra_cierre_viernes"] = barra_cierre_viernes.astype(float)
    out["hora_reapertura_lunes"] = hora_reapertura_lunes.astype(float)
    return out


def generate_signals(df, hora_cierre, debil_bars, sigma_n, k_sigma, stop_sigma):
    ind = indicators(df, hora_cierre, debil_bars, sigma_n, k_sigma, stop_sigma)
    close = df["close"]

    condicion_debilidad = ind["condicion_debilidad"].astype(bool)
    barra_cierre_viernes = ind["barra_cierre_viernes"].astype(bool)
    hora_reapertura_lunes = ind["hora_reapertura_lunes"].astype(bool)
    sigma_ret = ind["sigma_ret"]

    entries = (barra_cierre_viernes & condicion_debilidad).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    idx_entrada = -1

    close_vals = close.values
    reopen_vals = hora_reapertura_lunes.values
    sigma_vals = sigma_ret.values
    entry_vals = entries.values

    for i in range(n):
        if en_posicion:
            ret_desde_entrada = (close_vals[i] - precio_entrada) / precio_entrada
            sigma_actual = sigma_vals[idx_entrada]
            stop_activado = False
            if not math.isnan(sigma_actual):
                if ret_desde_entrada < -stop_sigma * sigma_actual:
                    stop_activado = True

            if reopen_vals[i] or stop_activado:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                idx_entrada = -1
                continue

        if (not en_posicion) and entry_vals[i]:
            en_posicion = True
            precio_entrada = close_vals[i]
            idx_entrada = i

    return entries, exits