import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ma_n": (50, 150, "int"),
    "hold_barras": (1, 12, "int"),
}


def indicators(df, hora_entrada, ma_n, hold_barras):
    close = df["close"]

    # Media móvil larga usada como filtro estructural de dirección.
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Distancia del cierre respecto a la media (valor continuo para inspección).
    dist_ma = close - ma

    # Hora del sello temporal de cada barra (valor continuo/discreto, sin adelanto).
    hora = pd.Series(df.index.hour, index=df.index)

    # Marca binaria (0/1) de si la barra coincide con la hora objetivo de entrada.
    en_ventana = (hora == hora_entrada).astype(int)

    out = pd.DataFrame(
        {
            "close": close,
            "ma": ma,
            "dist_ma": dist_ma,
            "hora": hora,
            "en_ventana": en_ventana,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, ma_n, hold_barras):
    ind = indicators(df, hora_entrada, ma_n, hold_barras)

    close = df["close"]
    ma = ind["ma"]
    hora = ind["hora"]

    # Filtro estructural: cierre de la barra ya cerrada por encima de su media larga.
    filtro_tendencia = close > ma

    # Entrada: barra cuya hora coincide con la ventana de liquidación europea,
    # y el filtro de tendencia ya está confirmado con datos de esa misma barra
    # (ni la hora ni la media usan información posterior).
    entries = (hora == hora_entrada) & filtro_tendencia
    entries = entries.fillna(False)

    # Salida: exactamente hold_barras barras después de cada entrada (tenencia fija).
    exits = entries.shift(hold_barras)
    exits = exits.fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits