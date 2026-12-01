import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _session_mask(index):
    # Sesión europea/americana: horas 07:00 a 20:00 UTC (excluye tramo asiático sintético)
    horas = index.hour
    return (horas >= 7) & (horas <= 20)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # df_a = usdchf, df_b = gbpusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    en_sesion = pd.Series(_session_mask(spread.index), index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_sesion"] = en_sesion

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    en_sesion = ind["en_sesion"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    sesion_vals = en_sesion.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        sesion_i = sesion_vals[i]
        valido = not math.isnan(zi) if isinstance(zi, float) else not pd.isna(zi)

        if posicion == 0:
            if valido and sesion_i:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            cerrar = False
            if valido and abs(zi) < umbral_salida:
                cerrar = True
            elif barras_en_pos >= hold_max:
                cerrar = True

            if cerrar:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto