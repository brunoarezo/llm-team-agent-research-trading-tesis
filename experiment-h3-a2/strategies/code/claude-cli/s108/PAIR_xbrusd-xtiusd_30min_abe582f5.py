import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_j": (3, 30, "int"),
    "umbral_j": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _preparar(df_a, df_b, ventana, ventana_j):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))
    diff_ret = ret_a - ret_b

    roll_std = diff_ret.rolling(window=ventana, min_periods=ventana).std()
    score = diff_ret / roll_std

    cum_prev = diff_ret.shift(1).rolling(window=ventana_j, min_periods=ventana_j).sum()
    umbral_prev = roll_std * math.sqrt(ventana_j)

    return idx, diff_ret, roll_std, score, cum_prev, umbral_prev


def indicators(df_a, df_b, ventana, umbral_z, ventana_j, umbral_j, hold_max):
    idx, diff_ret, roll_std, score, cum_prev, umbral_prev = _preparar(df_a, df_b, ventana, ventana_j)

    out = pd.DataFrame(index=idx)
    out["diff_ret"] = diff_ret
    out["roll_std"] = roll_std
    out["score"] = score
    out["cum_prev"] = cum_prev
    out["umbral_prev"] = umbral_prev
    out["extremo_previo"] = cum_prev.abs() > (umbral_j * umbral_prev)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_j, umbral_j, hold_max):
    idx, diff_ret, roll_std, score, cum_prev, umbral_prev = _preparar(df_a, df_b, ventana, ventana_j)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    diff_vals = np.array(diff_ret.to_numpy(), dtype=float, copy=True)
    score_vals = np.array(score.to_numpy(), dtype=float, copy=True)
    cum_prev_vals = np.array(cum_prev.to_numpy(), dtype=float, copy=True)
    umbral_prev_vals = np.array(umbral_prev.to_numpy(), dtype=float, copy=True)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1
    cum_desde_entrada = 0.0

    for i in range(n):
        d = diff_vals[i]
        s = score_vals[i]
        cp = cum_prev_vals[i]
        up = umbral_prev_vals[i]

        validos = not (np.isnan(d) or np.isnan(s) or np.isnan(cp) or np.isnan(up))
        no_extremo = validos and (abs(cp) <= umbral_j * up)

        if posicion == 0:
            if validos and no_extremo and s < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barra_entrada = i
                cum_desde_entrada = 0.0
            elif validos and no_extremo and s > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barra_entrada = i
                cum_desde_entrada = 0.0
        else:
            if not np.isnan(d):
                signo_previo = math.copysign(1.0, cum_desde_entrada) if cum_desde_entrada != 0.0 else 0.0
                cum_desde_entrada += d
                cambia_signo = (
                    signo_previo != 0.0
                    and cum_desde_entrada != 0.0
                    and math.copysign(1.0, cum_desde_entrada) != signo_previo
                )
                vuelve_a_cero = cum_desde_entrada == 0.0
            else:
                cambia_signo = False
                vuelve_a_cero = False

            duracion = i - barra_entrada
            cerrar = vuelve_a_cero or cambia_signo or duracion >= hold_max

            if cerrar:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barra_entrada = -1
                cum_desde_entrada = 0.0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto