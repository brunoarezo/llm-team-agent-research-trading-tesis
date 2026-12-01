import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (60, 300, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "rango_n": (50, 200, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ma_n, z_entry, rango_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    ma = spread.rolling(ma_n, min_periods=ma_n).mean()
    sd = spread.rolling(ma_n, min_periods=ma_n).std()
    z = (spread - ma) / sd

    rango_rel = (df_a["high"] - df_a["low"]) / df_a["close"]
    rango_mediana = rango_rel.rolling(rango_n, min_periods=rango_n).median()
    rango_amplio = rango_rel > rango_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["rango_rel"] = rango_rel
    out["rango_mediana"] = rango_mediana
    out["rango_amplio"] = rango_amplio
    return out


def generate_signals(df_a, df_b, ma_n, z_entry, rango_n, hold_max):
    ind = indicators(df_a, df_b, ma_n, z_entry, rango_n, hold_max)

    z = ind["z"]
    rango_amplio = ind["rango_amplio"].fillna(False)
    valido = z.notna() & ind["rango_mediana"].notna()

    barato = valido & (z < -z_entry) & rango_amplio
    caro = valido & (z > z_entry) & rango_amplio

    cruza_media = valido & (
        ((z.shift(1) < 0) & (z >= 0)) | ((z.shift(1) > 0) & (z <= 0))
    )
    cruza_media = cruza_media.fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    idx = df_a.index
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        salir_por_tiempo = posicion != 0 and barras_en_pos >= hold_max
        salir_por_media = posicion != 0 and bool(cruza_media.iloc[i])

        if posicion == 1 and (salir_por_media or salir_por_tiempo):
            salidas_largo.iloc[i] = True
            posicion = 0
            barras_en_pos = 0
        elif posicion == -1 and (salir_por_media or salir_por_tiempo):
            salidas_corto.iloc[i] = True
            posicion = 0
            barras_en_pos = 0

        if posicion == 0:
            if bool(barato.iloc[i]):
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif bool(caro.iloc[i]):
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto