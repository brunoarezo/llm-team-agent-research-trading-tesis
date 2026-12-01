import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "percentil_p": (0.2, 0.8, "float"),
    "max_bars": (10, 150, "int"),
}


def _spread_frame(df_a, df_b, ventana_z, percentil_p):
    a = df_a["close"].astype(float)
    b = df_b["close"].astype(float)
    idx = a.index.intersection(b.index)
    a = a.loc[idx]
    b = b.loc[idx]

    spread = np.log(a) - np.log(b)
    media = spread.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(ventana_z, min_periods=ventana_z).std()
    z = (spread - media) / desv

    umbral_disp = desv.rolling(500, min_periods=ventana_z).quantile(percentil_p)
    disp_ok = desv > umbral_disp

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "umbral_disp": umbral_disp,
            "disp_ok": disp_ok,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana_z, z_in, z_out, percentil_p, max_bars):
    return _spread_frame(df_a, df_b, ventana_z, percentil_p)


def generate_signals(df_a, df_b, ventana_z, z_in, z_out, percentil_p, max_bars):
    ind = _spread_frame(df_a, df_b, ventana_z, percentil_p)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    disp_ok = ind["disp_ok"].to_numpy()
    disp_ok = np.where(np.isnan(disp_ok.astype(float)), False, disp_ok).astype(bool)
    z_valid = ~np.isnan(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 neutral, 1 largo spread, -1 corto spread
    contador = 0

    for i in range(n):
        if not z_valid[i]:
            continue

        if posicion == 0:
            if disp_ok[i] and z[i] < -z_in:
                entradas_largo[i] = True
                posicion = 1
                contador = 0
            elif disp_ok[i] and z[i] > z_in:
                entradas_corto[i] = True
                posicion = -1
                contador = 0
        else:
            contador += 1
            salida = (abs(z[i]) < z_out) or (contador >= max_bars)
            if salida:
                if posicion == 1:
                    salidas_largo[i] = True
                elif posicion == -1:
                    salidas_corto[i] = True
                posicion = 0
                contador = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto