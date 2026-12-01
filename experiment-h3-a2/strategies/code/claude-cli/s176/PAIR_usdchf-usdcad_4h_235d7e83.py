import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).reindex(close_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z_score": z,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)
    z = ind["z_score"]

    z_out = umbral_z / 2.0

    entradas_largo = z < -umbral_z
    entradas_corto = z > umbral_z
    salidas = z.abs() < z_out

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas = salidas.fillna(False)

    salidas_largo = salidas.copy()
    salidas_corto = salidas.copy()

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto