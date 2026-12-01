import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "vol_max_pct": (0.5, 0.95, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, z_n):
    log_ret_a = np.log(df_a["close"]).diff()
    log_ret_b = np.log(df_b["close"]).diff()

    cum_ret_a = log_ret_a.rolling(window=z_n, min_periods=z_n).sum()
    cum_ret_b = log_ret_b.rolling(window=z_n, min_periods=z_n).sum()

    spread = cum_ret_a - cum_ret_b

    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desviacion = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    return spread, media, desviacion, z


def indicators(df_a, df_b, z_n, z_entrada, z_salida, vol_max_pct, hold_max):
    spread, media, desviacion, z = _spread_zscore(df_a, df_b, z_n)

    vol_realizada = z.rolling(window=z_n, min_periods=z_n).std()
    vol_umbral = vol_realizada.expanding(min_periods=z_n).quantile(vol_max_pct)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desviacion_spread"] = desviacion
    out["zscore"] = z
    out["vol_realizada"] = vol_realizada
    out["vol_umbral"] = vol_umbral
    out["filtro_vol_ok"] = vol_realizada < vol_umbral

    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, vol_max_pct, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, vol_max_pct, hold_max)

    z = ind["zscore"]
    filtro_ok = ind["filtro_vol_ok"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi and zi <= -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi >= z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto