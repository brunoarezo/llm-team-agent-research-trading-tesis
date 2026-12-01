import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_sal": (0.1, 1.5, "float"),
    "vol_min": (0.0001, 0.01, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_sal, vol_min):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_sal, vol_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_sal, vol_min)

    zscore = ind["zscore"]
    desv = ind["desv"]

    vol_ok = desv > vol_min
    valido = zscore.notna() & vol_ok

    entradas_largo = valido & (zscore < -umbral_z)
    entradas_corto = valido & (zscore > umbral_z)

    salidas_largo = valido & (zscore >= -umbral_sal)
    salidas_corto = valido & (zscore <= umbral_sal)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto