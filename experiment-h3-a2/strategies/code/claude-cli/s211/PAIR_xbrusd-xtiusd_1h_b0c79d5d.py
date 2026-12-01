import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "min_disp_pct": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, min_disp_pct):
    idx = df_a.index.intersection(df_b.index)

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    spread = spread.rename("spread")

    mu = spread.rolling(window=ventana, min_periods=ventana).mean()
    sd = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - mu) / sd

    sd_mediana = sd.rolling(window=ventana, min_periods=ventana).median()
    dispersion_ok = (sd > (min_disp_pct * sd_mediana)).fillna(False)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["mu"] = mu
    out["sd"] = sd
    out["z"] = z
    out["sd_mediana"] = sd_mediana
    out["dispersion_ok"] = dispersion_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, min_disp_pct):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, min_disp_pct)

    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"]
    z_valido = z.notna()

    largo_bruto = (z < -umbral_entrada) & dispersion_ok & z_valido
    corto_bruto = (z > umbral_entrada) & dispersion_ok & z_valido

    salida_reversion = (z.abs() < umbral_salida) & z_valido
    salida_emergencia = (z.abs() > umbral_stop) & z_valido
    salida_comun = (salida_reversion | salida_emergencia).fillna(False)

    entradas_largo = (largo_bruto & ~salida_comun).fillna(False)
    entradas_corto = (corto_bruto & ~salida_comun).fillna(False)

    salidas_largo = salida_comun.copy()
    salidas_corto = salida_comun.copy()

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto