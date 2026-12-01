import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 0.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / std

    vent_filtro = max(int(ventana) * 4, int(ventana) + 1)
    std_mediana = std.rolling(window=vent_filtro, min_periods=vent_filtro).median()
    amplitud_ok = std > std_mediana

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_mediana"] = std_mediana
    out["amplitud_ok"] = amplitud_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    amplitud_ok = ind["amplitud_ok"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    ok_vals = amplitud_ok.to_numpy()

    estado = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    en_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    en_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        okv = ok_vals[i]
        valido = not np.isnan(zv) and bool(okv)

        if estado == 0:
            if valido and zv < -umbral_z:
                estado = 1
                barras_en_pos = 0
                en_largo[i] = True
            elif valido and zv > umbral_z:
                estado = -1
                barras_en_pos = 0
                en_corto[i] = True
        elif estado == 1:
            barras_en_pos += 1
            salir = (not np.isnan(zv) and abs(zv) < umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                sal_largo[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            salir = (not np.isnan(zv) and abs(zv) < umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                sal_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(en_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(en_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto