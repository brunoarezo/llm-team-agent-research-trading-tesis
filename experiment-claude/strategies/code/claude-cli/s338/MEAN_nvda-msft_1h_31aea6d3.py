import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.1, 1.0, "float"),
    "k_stop": (2.5, 6.0, "float"),
    "vol_max": (1.2, 3.0, "float"),
}


def _compute_core(df_a, df_b, n_ma):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(n_ma, min_periods=n_ma).mean()
    desv = spread.rolling(n_ma, min_periods=n_ma).std()
    z = (spread - media) / desv

    n_reg = n_ma * 5
    desv_mediana = desv.rolling(n_reg, min_periods=n_reg).median()
    ratio_vol = desv / desv_mediana

    return spread, media, desv, z, ratio_vol


def indicators(df_a, df_b, n_ma, k_entrada, k_salida, k_stop, vol_max):
    spread, media, desv, z, ratio_vol = _compute_core(df_a, df_b, n_ma)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ratio_vol"] = ratio_vol
    out["filtro_ok"] = ratio_vol <= vol_max
    return out


def generate_signals(df_a, df_b, n_ma, k_entrada, k_salida, k_stop, vol_max):
    spread, media, desv, z, ratio_vol = _compute_core(df_a, df_b, n_ma)

    valido = z.notna() & ratio_vol.notna()
    filtro_ok = ratio_vol <= vol_max

    entradas_largo = valido & filtro_ok & (z < -k_entrada)
    entradas_corto = valido & filtro_ok & (z > k_entrada)

    # Salidas por reversión hacia la media (cruce de k_salida en dirección a cero)
    salidas_largo = valido & (z >= -k_salida)
    salidas_corto = valido & (z <= k_salida)

    # Stop por divergencia: |z| supera k_stop
    stop = valido & (z.abs() > k_stop)
    salidas_largo = salidas_largo | stop
    salidas_corto = salidas_corto | stop

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Exclusividad estricta entre las cuatro señales en la misma barra
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto