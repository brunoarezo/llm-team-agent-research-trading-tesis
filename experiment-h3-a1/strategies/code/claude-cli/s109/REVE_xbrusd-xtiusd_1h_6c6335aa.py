import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (5, 120, "int"),
}


def _zscore(df_a, df_b, ventana):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv
    return s, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    s, media, desv, z = _zscore(df_a, df_b, ventana)

    roll_n = max(3, ventana // 4)
    delta_s = s - s.shift(roll_n)
    roll_k = 1.5
    umbral_delta = roll_k * desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["delta_spread"] = delta_s
    out["umbral_delta"] = umbral_delta
    out["filtro_nivel_ok"] = delta_s.abs() < umbral_delta
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["zscore"]
    filtro_ok = ind["filtro_nivel_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            valido = filtro_vals[i]
            if valido and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if abs(zi) < exit_z:
                salir = True
            elif abs(zi) > stop_z:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto