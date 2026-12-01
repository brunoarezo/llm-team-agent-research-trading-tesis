import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "banda_salida": (0.1, 0.75, "float"),
    "barras_max": (5, 60, "int"),
    "percentil_vol_max": (70.0, 99.0, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    cum_a = ret_a.rolling(window=ventana, min_periods=ventana).sum()
    cum_b = ret_b.rolling(window=ventana, min_periods=ventana).sum()

    spread = cum_a - cum_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, zscore


def indicators(df_a, df_b, ventana, umbral_z, banda_salida, barras_max, percentil_vol_max):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, ventana)

    ventana_vol = 60
    vol_percentil = desv.rolling(window=ventana_vol, min_periods=ventana_vol).apply(
        lambda x: (x < x.iloc[-1]).sum() / len(x) * 100.0, raw=False
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = zscore
    out["vol_percentil"] = vol_percentil
    out["umbral_z"] = umbral_z
    out["banda_salida"] = banda_salida
    out["percentil_vol_max"] = percentil_vol_max

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, banda_salida, barras_max, percentil_vol_max):
    ind = indicators(
        df_a, df_b, ventana, umbral_z, banda_salida, barras_max, percentil_vol_max
    )
    zscore = ind["zscore"]
    vol_percentil = ind["vol_percentil"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    filtro_vol_ok = vol_percentil < percentil_vol_max

    # Estado: 0 = plano, 1 = largo el spread, -1 = corto el spread
    estado = 0
    barras_en_pos = 0

    z_vals = zscore.to_numpy()
    vol_ok_vals = filtro_vol_ok.to_numpy()

    for i in range(n):
        z = z_vals[i]
        vol_ok = bool(vol_ok_vals[i]) if not pd.isna(vol_ok_vals[i]) else False

        if np.isnan(z):
            continue

        if estado == 0:
            if vol_ok and z <= -umbral_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif vol_ok and z >= umbral_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if z >= -banda_salida or barras_en_pos >= barras_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if z <= banda_salida or barras_en_pos >= barras_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto