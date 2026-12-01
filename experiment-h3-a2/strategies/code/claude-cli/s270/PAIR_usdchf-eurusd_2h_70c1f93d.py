import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _residual(df_a, df_b, ancla_n):
    # df_a = usdchf, df_b = eurusd
    # suma de logs: cancela el dólar y deja el residuo euro-franco
    residuo = np.log(df_a["close"]) + np.log(df_b["close"])
    media = residuo.rolling(ancla_n, min_periods=ancla_n).mean()
    desv = residuo.rolling(ancla_n, min_periods=ancla_n).std()
    desv_ref = desv.rolling(ancla_n * 3, min_periods=ancla_n * 3).median()
    z = (residuo - media) / desv
    return residuo, media, desv, desv_ref, z


def indicators(df_a, df_b, ancla_n, z_entrada, z_salida, hold_max):
    residuo, media, desv, desv_ref, z = _residual(df_a, df_b, ancla_n)
    activo = desv > (desv_ref * 0.5)

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["desv_ref"] = desv_ref
    out["z"] = z
    out["activo"] = activo
    return out


def generate_signals(df_a, df_b, ancla_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ancla_n, z_entrada, z_salida, hold_max)
    z = ind["z"]
    activo = ind["activo"]
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & activo.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    activo_vals = activo.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            # sin datos suficientes: si hubiera posición abierta previamente,
            # se mantiene tal cual (no forzamos cierre con dato inválido)
            if posicion != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]
        act = activo_vals[i]

        if posicion == 0:
            if act and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif act and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto