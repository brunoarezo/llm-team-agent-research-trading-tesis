import pandas as pd
import numpy as np
import math

# Estrategia de PAR: continuación de fuerza relativa NDX vs SP500.
# "Largo" = largo ndx (df_a) / corto sp500 (df_b).
# "Corto" = corto ndx (df_a) / largo sp500 (df_b).

PARAM_SPACE = {
    "ventana_retorno": (15, 110, "int"),      # R: barras para el retorno relativo acumulado
    "ventana_ruptura": (15, 110, "int"),      # ventana para el máx/mín previo de fuerza relativa
    "margen_ruptura": (0.0, 1.5, "float"),    # margen en desviaciones estándar exigido para confirmar ruptura
    "max_barras_en_posicion": (20, 80, "int"),  # límite de barras en posición
}


def indicators(df_a, df_b, ventana_retorno, ventana_ruptura, margen_ruptura, max_barras_en_posicion):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(ventana_retorno)
    ret_b = log_b - log_b.shift(ventana_retorno)

    # Retorno relativo acumulado (fuerza relativa) de A frente a B sobre R barras
    rel_ret = ret_a - ret_b

    # Máximo/mínimo y desviación de la fuerza relativa en las R barras PREVIAS a la actual
    roll_max_prev = rel_ret.rolling(ventana_ruptura).max().shift(1)
    roll_min_prev = rel_ret.rolling(ventana_ruptura).min().shift(1)
    roll_std_prev = rel_ret.rolling(ventana_ruptura).std().shift(1)

    # Umbrales de ruptura (nuevo máximo / nuevo mínimo con margen de confirmación)
    breakout_upper = roll_max_prev + margen_ruptura * roll_std_prev
    breakout_lower = roll_min_prev - margen_ruptura * roll_std_prev

    out = pd.DataFrame(index=rel_ret.index)
    out["rel_ret"] = rel_ret
    out["roll_max_prev"] = roll_max_prev
    out["roll_min_prev"] = roll_min_prev
    out["roll_std_prev"] = roll_std_prev
    out["breakout_upper"] = breakout_upper
    out["breakout_lower"] = breakout_lower
    return out


def generate_signals(df_a, df_b, ventana_retorno, ventana_ruptura, margen_ruptura, max_barras_en_posicion):
    ind = indicators(df_a, df_b, ventana_retorno, ventana_ruptura, margen_ruptura, max_barras_en_posicion)

    rel_ret = ind["rel_ret"]
    breakout_upper = ind["breakout_upper"]
    breakout_lower = ind["breakout_lower"]

    valid = rel_ret.notna() & breakout_upper.notna() & breakout_lower.notna()

    raw_long_entry = (rel_ret > 0) & (rel_ret > breakout_upper) & valid
    raw_short_entry = (rel_ret < 0) & (rel_ret < breakout_lower) & valid

    idx = rel_ret.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    rel_vals = rel_ret.to_numpy()
    long_raw = raw_long_entry.to_numpy()
    short_raw = raw_short_entry.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        pos_at_start = position
        r = rel_vals[i]

        if pos_at_start == 1:
            bars_in_pos += 1
            sign_exit = (not np.isnan(r)) and (r <= 0.0)
            time_exit = bars_in_pos >= max_barras_en_posicion
            if sign_exit or time_exit:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0
        elif pos_at_start == -1:
            bars_in_pos += 1
            sign_exit = (not np.isnan(r)) and (r >= 0.0)
            time_exit = bars_in_pos >= max_barras_en_posicion
            if sign_exit or time_exit:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

        # Solo se evalúan entradas si el spread ya estaba plano ANTES de esta barra
        # (evita solapar salida y entrada en la misma barra).
        if pos_at_start == 0:
            if long_raw[i]:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif short_raw[i]:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto