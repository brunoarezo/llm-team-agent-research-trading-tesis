import pandas as pd
import numpy as np
import math

# Constantes estructurales, NO optimizables (forman parte de la tesis económica,
# no de la calibración estadística): ventana horaria post-fixing de Londres /
# pre-cierre americano, y magnitud de choque macro que invalida el desacople.
HOUR_START = 13   # hora (index.hour) a partir de la cual el fixing PM de Londres
HOUR_END = 22      # ya liquidó su flujo forzado y hasta el cierre de sesión US
SHOCK_MULT = 4.0   # múltiplo de la desviación típica de ret_a que se considera repricing macro
EPS = 1e-12

PARAM_SPACE = {
    "n_ancla": (10, 60, "int"),     # ventana corta de anclaje del ratio (orden de una sesión)
    "n_vol": (10, 60, "int"),       # ventana de normalización de volatilidad del spread
    "umbral_z": (1.0, 3.0, "float"),   # umbral de entrada del z-score del desacople
    "salida_z": (0.1, 0.9, "float"),   # umbral de recomposición para salir
    "hold_max": (4, 48, "int"),        # barras máximas de tenencia (vida útil de la prima)
}


def indicators(df_a, df_b, n_ancla, n_vol, umbral_z, salida_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    s_ma = s.rolling(n_ancla).mean()
    d = s - s_ma

    diff_s = s.diff()
    vol_s = diff_s.rolling(n_vol).std()
    z = d / (vol_s * math.sqrt(n_ancla) + EPS)

    ret_a = np.log(close_a).diff()
    vol_a = ret_a.rolling(n_vol).std()
    shock = ret_a.abs() > (SHOCK_MULT * vol_a)

    hour = df_a.index.hour
    hour_ok = pd.Series((hour >= HOUR_START) & (hour < HOUR_END), index=df_a.index)

    out = pd.DataFrame({
        "s": s,
        "s_ma": s_ma,
        "d": d,
        "vol_s": vol_s,
        "z": z,
        "ret_a": ret_a,
        "vol_a": vol_a,
        "shock": shock.astype(float),
        "hour_ok": hour_ok.astype(float),
    })
    return out


def generate_signals(df_a, df_b, n_ancla, n_vol, umbral_z, salida_z, hold_max):
    ind = indicators(df_a, df_b, n_ancla, n_vol, umbral_z, salida_z, hold_max)
    z = ind["z"]
    shock = ind["shock"].fillna(0).astype(bool)
    hour_ok = ind["hour_ok"].fillna(0).astype(bool)

    allowed = hour_ok & (~shock)

    raw_entry_long = (allowed & (z < -umbral_z)).fillna(False)
    raw_entry_short = (allowed & (z > umbral_z)).fillna(False)
    raw_exit_common = (z.abs() < salida_z).fillna(False)

    idx = df_a.index
    bar_num = pd.Series(np.arange(len(idx)), index=idx)
    day = pd.Series(idx.normalize(), index=idx)

    # Salida por tiempo: barras transcurridas desde la última entrada de cada lado,
    # calculado de forma vectorizada y causal (solo usa información pasada).
    last_bar_long = bar_num.where(raw_entry_long).ffill()
    time_exit_long = (bar_num - last_bar_long) >= hold_max

    last_bar_short = bar_num.where(raw_entry_short).ffill()
    time_exit_short = (bar_num - last_bar_short) >= hold_max

    # Cierre forzado adicional si la posición cruza al día siguiente.
    entry_day_long = day.where(raw_entry_long).ffill()
    day_over_long = day > entry_day_long

    entry_day_short = day.where(raw_entry_short).ffill()
    day_over_short = day > entry_day_short

    raw_exit_long = raw_exit_common | time_exit_long.fillna(False) | day_over_long.fillna(False)
    raw_exit_short = raw_exit_common | time_exit_short.fillna(False) | day_over_short.fillna(False)

    # Prioridad para garantizar exclusividad estricta entre las cuatro series:
    # entrada larga > entrada corta > salida larga > salida corta.
    entradas_largo = raw_entry_long
    entradas_corto = raw_entry_short & (~entradas_largo)
    salidas_largo = raw_exit_long & (~entradas_largo) & (~entradas_corto)
    salidas_corto = raw_exit_short & (~entradas_largo) & (~entradas_corto) & (~salidas_largo)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto