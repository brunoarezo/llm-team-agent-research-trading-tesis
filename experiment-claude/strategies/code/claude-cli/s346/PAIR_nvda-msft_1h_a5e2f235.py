import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
}


def _build_spread(df_a, df_b, vol_len):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    day = pd.Series(idx.date, index=idx)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    # Ancla diaria: cierre de la ULTIMA barra del dia ANTERIOR (no futura).
    last_close_a_per_day = log_a.groupby(day).last()
    last_close_b_per_day = log_b.groupby(day).last()

    # El ancla de un dia es el ultimo cierre del dia anterior.
    anchor_a_by_day = last_close_a_per_day.shift(1)
    anchor_b_by_day = last_close_b_per_day.shift(1)

    anchor_a = day.map(anchor_a_by_day)
    anchor_b = day.map(anchor_b_by_day)
    anchor_a.index = idx
    anchor_b.index = idx

    r_a = log_a - anchor_a
    r_b = log_b - anchor_b

    spread_intradia = r_a - r_b

    # posicion de la barra dentro del dia (0 = primera barra del dia)
    bar_pos = pd.Series(idx, index=idx).groupby(day).cumcount()
    bar_pos = bar_pos.astype(float)

    # volatilidad de las diferencias del spread, desplazada una barra
    diffs = spread_intradia.diff()
    vol = diffs.rolling(vol_len).std().shift(1)

    eps = 1e-12
    denom = vol * np.sqrt(bar_pos.replace(0, np.nan)) + eps
    z = spread_intradia / denom

    # numero de barras totales por dia, conocido solo al final del dia:
    # para no usar informacion futura, marcamos "ultima barra conocida hasta ahora"
    # usando el conteo de barras por dia del dia ANTERIOR (ya finalizado),
    # es decir, se asume que la sesion tiene la misma cantidad de barras que
    # el dia previo (informacion disponible de antemano, no futura).
    bars_per_day = pd.Series(idx, index=idx).groupby(day).transform("count")
    # bars_per_day aqui usaria el conteo del dia actual (futuro dentro del dia).
    # Para evitarlo, usamos el conteo del DIA ANTERIOR como estimador del total
    # de barras esperado para el dia en curso.
    bars_count_by_day = pd.Series(idx, index=idx).groupby(day).size()
    bars_prev_day = bars_count_by_day.shift(1)
    expected_bars_today = day.map(bars_prev_day)
    expected_bars_today.index = idx

    is_first_bar = bar_pos == 0
    # "ultima barra conocida" aproximada: la barra actual es la ultima si su
    # posicion + 1 alcanza o supera el numero de barras esperado (segun el dia
    # anterior), informacion disponible desde el inicio del dia, no futura.
    is_last_bar_est = (bar_pos + 1) >= expected_bars_today

    out = pd.DataFrame(index=idx)
    out["spread_intradia"] = spread_intradia
    out["vol"] = vol
    out["z"] = z
    out["bar_pos"] = bar_pos
    out["is_first_bar"] = is_first_bar
    out["is_last_bar_est"] = is_last_bar_est.fillna(False)
    return out


def indicators(df_a, df_b, vol_len, z_in, z_out, z_stop):
    return _build_spread(df_a, df_b, vol_len)


def generate_signals(df_a, df_b, vol_len, z_in, z_out, z_stop):
    ind = _build_spread(df_a, df_b, vol_len)

    z = ind["z"]
    is_first_bar = ind["is_first_bar"]
    is_last_bar_est = ind["is_last_bar_est"]

    valid = z.notna() & (~is_first_bar)

    entradas_largo = valid & (z < -z_in)
    entradas_corto = valid & (z > z_in)

    # Aseguramos exclusividad mutua (por construccion ya lo son, pero por
    # robustez numerica forzamos prioridad nula si coincidieran).
    both = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~both
    entradas_corto = entradas_corto & ~both

    salida_por_cierre = valid & (z.abs() < z_out)
    salida_por_stop = valid & (z.abs() > z_stop)
    salida_por_fin_sesion = is_last_bar_est

    salidas_largo = salida_por_cierre | salida_por_stop | salida_por_fin_sesion
    salidas_corto = salida_por_cierre | salida_por_stop | salida_por_fin_sesion

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto