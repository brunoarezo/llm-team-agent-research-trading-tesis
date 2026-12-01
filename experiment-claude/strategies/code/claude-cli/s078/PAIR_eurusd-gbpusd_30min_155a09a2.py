import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (10, 90, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "pct_vol": (0.4, 0.95, "float"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max, pct_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(z_n, min_periods=z_n).mean()
    desv = spread.rolling(z_n, min_periods=z_n).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    vol_rank = desv.rolling(500, min_periods=z_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, hold_max, pct_vol):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max, pct_vol)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    valido = z.notna() & vol_rank.notna()
    filtro_vol = vol_rank <= pct_vol

    cond_largo = valido & filtro_vol & (z < -z_entrada)
    cond_corto = valido & filtro_vol & (z > z_entrada)
    cond_salida_z = valido & (z.abs() < z_salida)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = z.index
    cond_largo_arr = cond_largo.values
    cond_corto_arr = cond_corto.values
    cond_salida_arr = cond_salida_z.values

    for i in range(n):
        if posicion == 0:
            if cond_largo_arr[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 1
            elif cond_corto_arr[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 1
        elif posicion == 1:
            barras_en_pos += 1
            if cond_salida_arr[i] or barras_en_pos > hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_salida_arr[i] or barras_en_pos > hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto