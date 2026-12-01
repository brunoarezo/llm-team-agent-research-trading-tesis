import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_referencia": (10, 16, "int"),
    "hora_entrada": (18, 22, "int"),
    "hora_salida": (21, 23, "int"),
    "umbral_caida": (0.001, 0.01, "float"),
    "vol_mult": (0.5, 2.5, "float"),
}


def indicators(df, hora_referencia, hora_entrada, hora_salida, umbral_caida, vol_mult):
    horas = df.index.hour
    dias = df.index.normalize()

    ref_close = pd.Series(np.where(horas == hora_referencia, df["close"], np.nan), index=df.index)
    ref_close_dia = ref_close.groupby(dias).transform(lambda s: s.ffill())

    entrada_close = pd.Series(np.where(horas == hora_entrada, df["close"], np.nan), index=df.index)
    entrada_close_dia = entrada_close.groupby(dias).transform(lambda s: s.ffill())

    retorno_ventana = (entrada_close_dia - ref_close_dia) / ref_close_dia

    vol_media_hora = df.groupby(horas)["volume"].transform(
        lambda s: s.rolling(20, min_periods=5).mean().shift(1)
    )
    vol_ratio = df["volume"] / vol_media_hora

    out = pd.DataFrame(index=df.index)
    out["hora"] = horas
    out["ref_close_dia"] = ref_close_dia
    out["entrada_close_dia"] = entrada_close_dia
    out["retorno_ventana"] = retorno_ventana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, hora_referencia, hora_entrada, hora_salida, umbral_caida, vol_mult):
    ind = indicators(df, hora_referencia, hora_entrada, hora_salida, umbral_caida, vol_mult)
    horas = ind["hora"]

    es_barra_entrada = horas == hora_entrada
    caida_suficiente = ind["retorno_ventana"] < -umbral_caida
    flujo_activo = ind["vol_ratio"] > vol_mult

    condicion_entrada_en_barra = es_barra_entrada & caida_suficiente & flujo_activo
    entries = condicion_entrada_en_barra.shift(1).fillna(False).astype(bool)

    dias = df.index.normalize()
    es_barra_salida = horas == hora_salida
    exits_horario = es_barra_salida.copy()

    exits = exits_horario & (~entries)

    return entries, exits