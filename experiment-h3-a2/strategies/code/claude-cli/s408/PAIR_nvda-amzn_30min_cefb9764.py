import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 0.75, "float"),
    "n_dias": (10, 80, "int"),
    "hold_bars": (2, 12, "int"),
    "barras_max": (3, 12, "int"),
}


def _sesion_prep(df_a, df_b):
    # Alinear por fecha-hora común a ambos
    idx_comun = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx_comun].sort_index()
    b = df_b.loc[idx_comun].sort_index()

    fecha = a.index.date
    sesion_id = pd.Series(fecha, index=a.index)
    # número de barra dentro de la sesión (0 = primera barra, el open de referencia)
    pos_en_sesion = sesion_id.groupby(sesion_id).cumcount()

    # open de la sesión = open de la primera barra del día, propagado hacia adelante
    open_sesion_a = a["open"].where(pos_en_sesion == 0).groupby(sesion_id).ffill()
    open_sesion_b = b["open"].where(pos_en_sesion == 0).groupby(sesion_id).ffill()

    r_a = a["close"] / open_sesion_a - 1.0
    r_b = b["close"] / open_sesion_b - 1.0
    d = r_a - r_b

    return a, b, sesion_id, pos_en_sesion, d


def indicators(df_a, df_b, z_entrada, z_salida, n_dias, hold_bars, barras_max):
    a, b, sesion_id, pos_en_sesion, d = _sesion_prep(df_a, df_b)

    # sigma: desviación típica de d en la misma posición horaria de las n_dias sesiones
    # previas YA CERRADAS (excluye la sesión en curso).
    df_tmp = pd.DataFrame({"sesion_id": sesion_id.values, "pos": pos_en_sesion.values, "d": d.values}, index=d.index)

    sigma = pd.Series(np.nan, index=d.index)
    for pos_val, grupo in df_tmp.groupby("pos"):
        # para cada posición horaria, desviación móvil sobre sesiones previas (shift(1))
        s = grupo["d"].rolling(window=n_dias, min_periods=max(5, n_dias // 2)).std().shift(1)
        sigma.loc[grupo.index] = s.values

    z = d / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=d.index)
    out["r_a"] = (a["close"] / (a["open"].where(pos_en_sesion == 0).groupby(sesion_id).ffill())) - 1.0
    out["r_b"] = (b["close"] / (b["open"].where(pos_en_sesion == 0).groupby(sesion_id).ffill())) - 1.0
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    out["pos_en_sesion"] = pos_en_sesion.values
    out["sesion_id"] = sesion_id.values

    return out


def generate_signals(df_a, df_b, z_entrada, z_salida, n_dias, hold_bars, barras_max):
    ind = indicators(df_a, df_b, z_entrada, z_salida, n_dias, hold_bars, barras_max)

    idx = ind.index
    z = ind["z"]
    pos_en_sesion = ind["pos_en_sesion"]
    sesion_id = ind["sesion_id"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # última barra de cada sesión
    sesion_arr = sesion_id.values
    ultima_barra_sesion = np.zeros(n, dtype=bool)
    for i in range(n):
        if i == n - 1 or sesion_arr[i] != sesion_arr[i + 1]:
            ultima_barra_sesion[i] = True

    z_vals = z.values
    pos_vals = pos_en_sesion.values

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not math.isnan(zi) if zi is not None else False
        try:
            valido = not np.isnan(zi)
        except TypeError:
            valido = False

        if estado == 0:
            if valido and pos_vals[i] < barras_max:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            cerrar = False
            if valido and abs(zi) < z_salida:
                cerrar = True
            if barras_en_pos >= hold_bars:
                cerrar = True
            if ultima_barra_sesion[i]:
                cerrar = True

            if cerrar:
                if estado == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto