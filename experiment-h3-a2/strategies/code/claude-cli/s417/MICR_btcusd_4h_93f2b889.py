import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 20, "int"),
    "ventana_horas": (4, 8, "int"),
    "push_bars": (2, 5, "int"),
    "push_sd": (1.0, 2.0, "float"),
    "vol_len": (60, 180, "int"),
}


def _hora_en_ventana(hour_series, hora_ini, ventana_horas):
    offset = (hour_series - hora_ini) % 24
    return offset < ventana_horas


def indicators(df, hora_ini, ventana_horas, push_bars, push_sd, vol_len):
    close = df["close"]
    volume = df["volume"]

    ret1 = close.pct_change()

    # retorno acumulado de las últimas push_bars barras cerradas
    push_ret = close.pct_change(push_bars)

    # desviación típica del retorno por barra, escalada por sqrt(push_bars)
    bar_std = ret1.rolling(vol_len).std()
    scaled_std = bar_std * math.sqrt(push_bars)

    # volumen medio de tics de las últimas push_bars barras vs media de vol_len barras
    vol_push_mean = volume.rolling(push_bars).mean()
    vol_ref_mean = volume.rolling(vol_len).mean()

    sma_vol_len = close.rolling(vol_len).mean()

    hour = df.index.hour
    in_window = pd.Series(_hora_en_ventana(hour, hora_ini, ventana_horas), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["push_ret"] = push_ret
    out["scaled_std"] = scaled_std
    out["push_z"] = push_ret / scaled_std.replace(0, np.nan)
    out["vol_push_mean"] = vol_push_mean
    out["vol_ref_mean"] = vol_ref_mean
    out["sma_vol_len"] = sma_vol_len
    out["in_window"] = in_window.astype(float)

    return out


def generate_signals(df, hora_ini, ventana_horas, push_bars, push_sd, vol_len):
    close = df["close"]
    ind = indicators(df, hora_ini, ventana_horas, push_bars, push_sd, vol_len)

    in_window = ind["in_window"].astype(bool)
    push_ret = ind["push_ret"]
    scaled_std = ind["scaled_std"]
    vol_push_mean = ind["vol_push_mean"]
    vol_ref_mean = ind["vol_ref_mean"]
    sma_vol_len = ind["sma_vol_len"]

    # condicion de desplazamiento de inventario materializado: caida grande vs ruido propio
    push_condition = (push_ret < 0) & (push_ret.abs() > (push_sd * scaled_std))

    # filtro de naturaleza del flujo: volumen de tics no supera su media
    vol_condition = vol_push_mean <= vol_ref_mean

    raw_entry = in_window & push_condition & vol_condition

    # todo evaluado sobre shift(1): usamos la barra cerrada anterior para decidir
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    # salida: recupera la media móvil de vol_len barras
    exit_recover = close > sma_vol_len
    exits = exit_recover.shift(1).fillna(False).astype(bool)

    return entries, exits