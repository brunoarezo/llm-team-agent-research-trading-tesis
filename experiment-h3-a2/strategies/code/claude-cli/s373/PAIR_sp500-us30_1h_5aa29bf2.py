import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (6, 72, "int"),
}


def _compute_z(df_a, df_b, ventana, desv_min=0.1):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana).mean().shift(1)
    desv = r.rolling(ventana).std().shift(1)
    z = (r - media) / desv

    desv_mediana = desv.rolling(250).median()
    desv_ok = desv >= (desv_min * desv_mediana)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_ok"] = desv_ok
    return out


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    return _compute_z(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = _compute_z(df_a, df_b, ventana)
    z = ind["z"]
    desv_ok = ind["desv_ok"].fillna(False)
    valid = z.notna() & desv_ok

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if posicion == 0:
            if vi and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi):
                if abs(zi) < z_salida:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi):
                if abs(zi) < z_salida:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto