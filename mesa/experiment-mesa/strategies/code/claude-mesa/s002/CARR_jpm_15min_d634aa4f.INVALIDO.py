import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "pct_rango_max": (0.3, 0.8, "float"),
    "dist_vwap_min_sigma": (0.05, 0.8, "float"),
    "barras_antes_cierre": (6, 20, "int"),
    "vent_pct": (20, 120, "int"),
}


def indicators(df, pct_rango_max, dist_vwap_min_sigma, barras_antes_cierre, vent_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    dates = pd.Series(df.index.date, index=df.index)
    n_bars_por_sesion = dates.groupby(dates).transform("size")
    sesion_valida = (n_bars_por_sesion == 26)

    row_num = dates.groupby(dates).cumcount()
    pos = row_num - n_bars_por_sesion  # -26 .. -1 dentro de la sesion

    p0 = -int(barras_antes_cierre)

    # Acumulados dentro de la sesion, solo con datos hasta la barra actual inclusive
    cummax_high = high.groupby(dates).cummax()
    cummin_low = low.groupby(dates).cummin()
    rango_parcial = (cummax_high - cummin_low) / close

    cum_pv = (close * volume).groupby(dates).cumsum()
    cum_vol = volume.groupby(dates).cumsum()
    vwap_cum = cum_pv / cum_vol

    dist_vwap_frac = (close - vwap_cum) / close

    log_ret = np.log(close / close.groupby(dates).shift(1))

    # Serie a nivel de sesion con el valor en la posicion p0 (solo sesiones de 26 barras)
    es_pos_p0 = sesion_valida & (pos == p0)
    fecha_sesion = dates[es_pos_p0]

    rango_p0_por_sesion = rango_parcial[es_pos_p0].copy()
    rango_p0_por_sesion.index = fecha_sesion.values
    rango_p0_por_sesion = rango_p0_por_sesion.sort_index()

    sesion_var = log_ret.where(sesion_valida).groupby(dates).var()
    sesion_var = sesion_var.sort_index()

    vent = int(vent_pct)
    # Percentil de rango parcial medido en la MISMA posicion negativa, solo con sesiones previas (shift(1))
    umbral_rango_por_sesion = (
        rango_p0_por_sesion.shift(1).rolling(vent, min_periods=vent).quantile(pct_rango_max)
    )
    # Sigma de barra: promedio de varianzas intradiarias de las vent_pct sesiones completas previas
    var_media_prev = sesion_var.shift(1).rolling(vent, min_periods=vent).mean()
    sigma_barra_por_sesion = np.sqrt(var_media_prev)

    umbral_rango_map = dates.map(umbral_rango_por_sesion)
    sigma_barra_map = dates.map(sigma_barra_por_sesion)

    out = pd.DataFrame(index=df.index)
    out["rango_parcial"] = rango_parcial
    out["vwap_cum"] = vwap_cum
    out["dist_vwap_frac"] = dist_vwap_frac
    out["sigma_barra"] = sigma_barra_map
    out["umbral_rango_pct"] = umbral_rango_map
    out["pos"] = pos
    out["sesion_valida"] = sesion_valida.astype(float)
    return out


def generate_signals(df, pct_rango_max, dist_vwap_min_sigma, barras_antes_cierre, vent_pct):
    ind = indicators(df, pct_rango_max, dist_vwap_min_sigma, barras_antes_cierre, vent_pct)

    dates = pd.Series(df.index.date, index=df.index)
    n_bars_por_sesion = dates.groupby(dates).transform("size")
    sesion_valida = (n_bars_por_sesion == 26)
    row_num = dates.groupby(dates).cumcount()
    pos = row_num - n_bars_por_sesion

    p0 = -int(barras_antes_cierre)
    p_exit = -2

    datos_validos = ind["umbral_rango_pct"].notna() & ind["sigma_barra"].notna()

    cond_rango = ind["rango_parcial"] <= ind["umbral_rango_pct"]
    cond_vwap = ind["dist_vwap_frac"] >= (dist_vwap_min_sigma * ind["sigma_barra"])

    es_pos_p0 = sesion_valida & (pos == p0)

    entradas_mask = es_pos_p0 & datos_validos & cond_rango & cond_vwap
    entradas = entradas_mask.fillna(False).astype(bool)

    fechas_con_entrada = set(dates[entradas].values.tolist())
    es_pos_exit = sesion_valida & (pos == p_exit)
    fecha_tiene_entrada = dates.isin(fechas_con_entrada)

    salidas_mask = es_pos_exit & fecha_tiene_entrada
    salidas = salidas_mask.fillna(False).astype(bool)

    return entradas, salidas