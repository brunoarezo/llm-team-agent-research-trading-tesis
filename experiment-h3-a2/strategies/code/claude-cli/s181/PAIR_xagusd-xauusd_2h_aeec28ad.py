import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "pct_vol_max": (0.5, 0.95, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, pct_vol_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a - log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desvio = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desvio

    lookback = ventana * 5
    min_periods_vol = max(ventana, 20)
    vol_umbral = desvio.rolling(window=lookback, min_periods=min_periods_vol).quantile(pct_vol_max)

    regimen_ok = desvio < vol_umbral

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["vol_umbral"] = vol_umbral
    out["regimen_ok"] = regimen_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, pct_vol_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, pct_vol_max)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    z_valido = z.notna()

    entradas_largo = z_valido & regimen_ok & (z < -umbral_entrada)
    entradas_corto = z_valido & regimen_ok & (z > umbral_entrada)

    salidas_largo = z_valido & ((z > -umbral_salida) | (z < -umbral_stop))
    salidas_corto = z_valido & ((z < umbral_salida) | (z > umbral_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto