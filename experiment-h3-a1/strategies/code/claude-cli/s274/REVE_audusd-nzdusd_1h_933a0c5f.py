import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (2, 12, "int"),
    "n_z": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}

# Franja horaria de baja liquidez (Sídney-Tokio): 21h a 6h, horas del dato.
_H_INI = 21
_H_FIN = 6


def _sesion_baja_liquidez(index):
    h = index.hour
    if _H_INI <= _H_FIN:
        return (h >= _H_INI) & (h <= _H_FIN)
    return (h >= _H_INI) | (h <= _H_FIN)


def indicators(df_a, df_b, n_ret, n_z, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    r_aud = np.log(close_a) - np.log(close_a.shift(n_ret))
    r_nzd = np.log(close_b) - np.log(close_b.shift(n_ret))

    d = r_aud - r_nzd
    media_d = d.rolling(n_z, min_periods=n_z).mean()
    std_d = d.rolling(n_z, min_periods=n_z).std(ddof=0)
    std_d_safe = std_d.replace(0.0, np.nan)

    z = (d - media_d) / std_d_safe

    sesion_valida = pd.Series(_sesion_baja_liquidez(idx), index=idx)

    out = pd.DataFrame(index=idx)
    out["r_aud"] = r_aud
    out["r_nzd"] = r_nzd
    out["d"] = d
    out["media_d"] = media_d
    out["std_d"] = std_d
    out["z"] = z
    out["sesion_valida"] = sesion_valida
    return out


def generate_signals(df_a, df_b, n_ret, n_z, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_z, z_entry, z_exit, hold_max)
    z = ind["z"]
    sesion = ind["sesion_valida"].fillna(False)

    cond_largo = ((z < -z_entry) & sesion).fillna(False)
    cond_corto = ((z > z_entry) & sesion).fillna(False)
    cond_salida_z = (z.abs() <= z_exit).fillna(False)

    raw_largo = cond_largo.to_numpy()
    raw_corto = cond_corto.to_numpy()
    salida_z_arr = cond_salida_z.to_numpy()

    n = len(z)
    out_entrada_largo = np.zeros(n, dtype=bool)
    out_entrada_corto = np.zeros(n, dtype=bool)
    out_salida_largo = np.zeros(n, dtype=bool)
    out_salida_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        salio_esta_barra = False

        if posicion == 1:
            barras_en_pos += 1
            if salida_z_arr[i] or barras_en_pos >= hold_max:
                out_salida_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_esta_barra = True
        elif posicion == -1:
            barras_en_pos += 1
            if salida_z_arr[i] or barras_en_pos >= hold_max:
                out_salida_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_esta_barra = True

        if posicion == 0 and not salio_esta_barra:
            if raw_largo[i]:
                out_entrada_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif raw_corto[i]:
                out_entrada_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(out_entrada_largo, index=z.index)
    salidas_largo = pd.Series(out_salida_largo, index=z.index)
    entradas_corto = pd.Series(out_entrada_corto, index=z.index)
    salidas_corto = pd.Series(out_salida_corto, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto