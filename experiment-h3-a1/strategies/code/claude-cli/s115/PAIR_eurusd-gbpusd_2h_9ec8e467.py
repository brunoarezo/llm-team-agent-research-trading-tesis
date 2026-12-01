import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)

    log_a = np.log(df_a.loc[idx, "close"])
    log_b = np.log(df_b.loc[idx, "close"])

    # Beta de regresion rodante (cov/var), calculada solo con barras cerradas
    # (ventana trailing terminada en la barra actual, sin usar informacion futura).
    cov_ab = log_a.rolling(ventana).cov(log_b)
    var_b = log_b.rolling(ventana).var()
    beta = cov_ab / var_b

    # Residuo ~ eurgbp sintetico
    residuo = log_a - beta * log_b

    media_residuo = residuo.rolling(ventana).mean()
    desv_residuo = residuo.rolling(ventana).std()
    z = (residuo - media_residuo) / desv_residuo

    delta_residuo = residuo - residuo.shift(1)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "beta": beta,
            "residuo": residuo,
            "media_residuo": media_residuo,
            "desv_residuo": desv_residuo,
            "z": z,
            "delta_residuo": delta_residuo,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].values
    delta_vals = ind["delta_residuo"].values

    posicion = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        di = delta_vals[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        if posicion == 0:
            # Spread barato y en reversion (el residuo ya empieza a subir hacia el ancla)
            if zi <= -z_entry and di > 0:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            # Spread caro y en reversion (el residuo ya empieza a bajar hacia el ancla)
            elif zi >= z_entry and di < 0:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = (
                abs(zi) <= z_exit
                or abs(zi) >= z_stop
                or barras_en_posicion >= hold_max
            )
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto