import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_media": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "hold_max": (5, 80, "int"),
}


def _log_ratio_stats(df_a, df_b, vent_media):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(vent_media).mean()
    desvio = log_ratio.rolling(vent_media).std()
    z = (log_ratio - media) / desvio.replace(0, np.nan)
    desvio_mediana = desvio.rolling(250).median()
    return log_ratio, media, desvio, z, desvio_mediana


def indicators(df_a, df_b, vent_media, z_entrada, vol_mult, hold_max):
    log_ratio, media, desvio, z, desvio_mediana = _log_ratio_stats(
        df_a, df_b, vent_media
    )
    regimen_ok = desvio <= (vol_mult * desvio_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["desvio_mediana"] = desvio_mediana
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, vent_media, z_entrada, vol_mult, hold_max):
    ind = indicators(df_a, df_b, vent_media, z_entrada, vol_mult, hold_max)
    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    reg_vals = regimen_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        regi = reg_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if regi and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif regi and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto