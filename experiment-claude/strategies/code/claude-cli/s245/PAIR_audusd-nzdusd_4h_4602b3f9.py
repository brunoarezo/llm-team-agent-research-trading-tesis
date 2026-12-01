import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "act_ratio": (1.05, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, act_ratio, hold_max):
    idx = df_a.index.intersection(df_b.index)

    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]
    vol_a = df_a["volume"].loc[idx]
    vol_b = df_b["volume"].loc[idx]

    # spread en log-precios (solo con datos ya cerrados)
    s = np.log(close_a) - np.log(close_b)
    media_s = s.rolling(ventana, min_periods=ventana).mean()
    std_s = s.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (s - media_s) / std_s

    # actividad relativa (tics/volumen) normalizada por su propia media movil
    media_vol_a = vol_a.rolling(ventana, min_periods=ventana).mean()
    media_vol_b = vol_b.rolling(ventana, min_periods=ventana).mean()
    act_a = vol_a / media_vol_a
    act_b = vol_b / media_vol_b
    r = act_a / act_b

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["media_s"] = media_s
    out["std_s"] = std_s
    out["z"] = z
    out["act_a"] = act_a
    out["act_b"] = act_b
    out["r"] = r
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, act_ratio, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, act_ratio, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].values
    r = ind["r"].values

    # condiciones RAW por barra (mutuamente excluyentes por construccion,
    # ya que z<-z_in y z>z_in no pueden ser ambas verdaderas)
    raw_long = np.where(
        np.isnan(z) | np.isnan(r), False, (z < -z_in) & (r > act_ratio)
    )
    raw_short = np.where(
        np.isnan(z) | np.isnan(r), False, (z > z_in) & (r < (1.0 / act_ratio))
    )

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        z_valido = not math.isnan(zi)

        if position == 0:
            if raw_long[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif raw_short[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            salir = False
            if z_valido and abs(zi) < z_out:
                salir = True
            elif bars_held >= hold_max:
                salir = True

            if salir:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto