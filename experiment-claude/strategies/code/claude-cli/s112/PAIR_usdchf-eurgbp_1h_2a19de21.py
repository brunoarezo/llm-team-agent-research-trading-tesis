import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "cooldown": (1, 20, "int"),
}


def _zscore(spread, ventana):
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0, np.nan)
    return media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, cooldown):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media, desv, z = _zscore(spread, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, cooldown):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, cooldown)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    ultima_senal_idx = -10**9  # barra en la que se emitió la última entrada

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            puede_entrar = (i - ultima_senal_idx) > cooldown
            if puede_entrar and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
                ultima_senal_idx = i
            elif puede_entrar and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
                ultima_senal_idx = i
        else:
            barras_en_pos += 1
            salir = False
            if abs(zi) < umbral_salida:
                salir = True
            elif abs(zi) > umbral_stop:
                salir = True
            elif barras_en_pos >= 100:
                # límite de seguridad de tiempo en posición, ver hold_max abajo
                pass

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto