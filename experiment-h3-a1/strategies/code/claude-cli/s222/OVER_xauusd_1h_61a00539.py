import pandas as pd

PARAM_SPACE = {
    "hora_apertura_us": (10, 16, "int"),
    "hora_entrada": (19, 23, "int"),
    "hora_salida": (5, 9, "int"),
    "umbral_ret": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, hora_apertura_us, hora_entrada, hora_salida, umbral_ret, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hora = df.index.hour
    dia = df.index.normalize()

    es_apertura_us = pd.Series(hora == hora_apertura_us, index=df.index)
    precio_apertura_us = close.where(es_apertura_us)
    precio_apertura_us = precio_apertura_us.groupby(dia).ffill()

    variacion_sesion_us = close - precio_apertura_us
    umbral_caida = -umbral_ret * atr

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "precio_apertura_us": precio_apertura_us,
            "variacion_sesion_us": variacion_sesion_us,
            "umbral_caida": umbral_caida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura_us, hora_entrada, hora_salida, umbral_ret, atr_n):
    ind = indicators(df, hora_apertura_us, hora_entrada, hora_salida, umbral_ret, atr_n)
    hora = df.index.hour

    es_hora_entrada = hora == hora_entrada
    es_hora_salida = hora == hora_salida

    tiene_referencia = ind["precio_apertura_us"].notna() & ind["atr"].notna()
    no_hubo_desplome = ind["variacion_sesion_us"] >= ind["umbral_caida"]

    entries = pd.Series(es_hora_entrada, index=df.index) & tiene_referencia & no_hubo_desplome
    exits = pd.Series(es_hora_salida, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits