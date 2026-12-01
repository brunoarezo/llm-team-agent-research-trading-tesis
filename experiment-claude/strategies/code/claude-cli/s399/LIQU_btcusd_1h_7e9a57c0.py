import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_caida": (2, 8, "int"),
    "z_caida": (1.0, 3.5, "float"),
    "mult_actividad": (1.2, 4.0, "float"),
    "ventana_media": (6, 25, "int"),
}


def indicators(df, barras_caida, z_caida, mult_actividad, ventana_media):
    close = df["close"]
    volume = df["volume"]

    ret_acum = close.pct_change(periods=barras_caida)

    ret_1 = close.pct_change(1)
    vol_ret = ret_1.rolling(window=100, min_periods=barras_caida * 5).std()
    vol_ajustada = vol_ret * np.sqrt(float(barras_caida))

    umbral_caida = -z_caida * vol_ajustada

    vol_media = volume.rolling(window=50, min_periods=10).mean()
    actividad_ratio = volume / vol_media

    media_movil = close.rolling(window=ventana_media, min_periods=ventana_media).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["vol_ajustada"] = vol_ajustada
    out["umbral_caida"] = umbral_caida
    out["actividad_ratio"] = actividad_ratio
    out["media_movil"] = media_movil
    return out


def generate_signals(df, barras_caida, z_caida, mult_actividad, ventana_media):
    ind = indicators(df, barras_caida, z_caida, mult_actividad, ventana_media)
    close = df["close"]

    caida_forzada = ind["ret_acum"] < ind["umbral_caida"]
    actividad_alta = ind["actividad_ratio"] > mult_actividad

    entries = (caida_forzada & actividad_alta).fillna(False)

    vuelta_media = close > ind["media_movil"]

    limite_tiempo = 3 * ventana_media
    barras_desde_entrada = pd.Series(np.nan, index=df.index)
    ultimo_idx = None
    contador = np.full(len(df), np.nan)
    activo = False
    cnt = 0
    entries_vals = entries.values
    for i in range(len(df)):
        if entries_vals[i]:
            activo = True
            cnt = 0
        elif activo:
            cnt += 1
        contador[i] = cnt if activo else np.nan

    salida_tiempo = pd.Series(contador, index=df.index) >= limite_tiempo

    exits = (vuelta_media | salida_tiempo).fillna(False)
    exits = exits & (~entries)

    return entries, exits