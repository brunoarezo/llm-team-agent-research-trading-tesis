import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_banda": (150, 600, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, n_banda, z_entrada, z_salida, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=n_banda, min_periods=n_banda).mean()
    desv = spread.rolling(window=n_banda, min_periods=n_banda).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["z_stop"] = z_stop

    return out


def generate_signals(df_a, df_b, n_banda, z_entrada, z_salida, z_stop):
    ind = indicators(df_a, df_b, n_banda, z_entrada, z_salida, z_stop)
    z = ind["z"]

    valido = z.notna()

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    salidas_largo = valido & ((z > -z_salida) | (z < -z_stop))
    salidas_corto = valido & ((z < z_salida) | (z > z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto