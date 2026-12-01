import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 4, "int"),
    "hora_fin": (4, 7, "int"),
    "hora_salida": (7, 11, "int"),
    "umbral_caida": (0.2, 2.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, periodo=24):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def _referencia_americana(df, hora_ini):
    # Cierre de la última barra antes de que comience la ventana asiática
    # (referencia al "cierre americano" ya materializado, sin usar info futura).
    hora = df.index.hour
    es_ref = hora == ((hora_ini - 1) % 24)
    ref = df["close"].where(es_ref)
    ref = ref.ffill()
    ref = ref.shift(1)  # solo referencia ya cerrada, no la barra actual
    return ref


def indicators(df, hora_ini, hora_fin, hora_salida, umbral_caida, stop_atr):
    atr = _atr(df, 24)
    ref_close = _referencia_americana(df, hora_ini)
    caida = (ref_close - df["close"]) / atr

    hora = pd.Series(df.index.hour, index=df.index)
    en_ventana_asia = (hora >= hora_ini) & (hora <= hora_fin)
    en_ventana_salida = (hora >= hora_salida) & (hora <= (hora_salida + 2))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref_close_americano"] = ref_close
    out["caida_en_atr"] = caida
    out["en_ventana_asia"] = en_ventana_asia
    out["en_ventana_salida"] = en_ventana_salida
    out["nivel_stop"] = df["close"] - stop_atr * atr
    return out


def generate_signals(df, hora_ini, hora_fin, hora_salida, umbral_caida, stop_atr):
    ind = indicators(df, hora_ini, hora_fin, hora_salida, umbral_caida, stop_atr)

    condicion_entrada = (
        ind["en_ventana_asia"]
        & (ind["caida_en_atr"] >= umbral_caida)
        & ind["ref_close_americano"].notna()
        & ind["atr"].notna()
    )

    fecha = pd.Series(df.index.date, index=df.index)
    ya_entro_hoy = pd.Series(False, index=df.index)
    entradas = pd.Series(False, index=df.index)

    # Máximo una entrada por día: nos quedamos con la primera señal válida del día.
    primera_del_dia = condicion_entrada & (~condicion_entrada.groupby(fecha).cumsum().shift(1).fillna(0).astype(bool))
    entradas = condicion_entrada & primera_del_dia

    # Salida: ventana de apertura de Londres, o recuperación del cierre americano de referencia,
    # o rotura del stop en ATR. Todo evaluado con datos ya conocidos en la barra actual.
    recupera_referencia = df["close"] >= ind["ref_close_americano"]
    toca_stop = df["low"] <= ind["nivel_stop"]

    salidas = ind["en_ventana_salida"] | recupera_referencia | toca_stop
    salidas = salidas.fillna(False)

    entradas = entradas.fillna(False)

    return entradas, salidas