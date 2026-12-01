import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "vol_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (24, 240, "int"),
}


def indicators(df_a, df_b, z_n, vol_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    s = s.reindex(df_a.index)

    media = s.rolling(window=z_n, min_periods=z_n).mean()
    desviacion = s.rolling(window=z_n, min_periods=z_n).std()

    z = (s - media) / desviacion

    vol_mediana = desviacion.rolling(window=vol_n, min_periods=vol_n).median()
    vol_filtro = desviacion > vol_mediana

    out = pd.DataFrame(
        {
            "s": s,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "vol_mediana": vol_mediana,
            "vol_filtro": vol_filtro,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, vol_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_n, vol_n, z_in, z_out, hold_max)
    z = ind["z"]
    vol_filtro = ind["vol_filtro"].fillna(False)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    vol_vals = vol_filtro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto