import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_lenta": (60, 320, "int"),
    "ventana_rapida": (8, 35, "int"),
    "profundidad_atr": (0.2, 1.8, "float"),
    "max_barras": (6, 40, "int"),
}


def indicators(df, ventana_lenta, ventana_rapida, profundidad_atr, max_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_lenta = close.rolling(ventana_lenta).mean()
    media_rapida = close.rolling(ventana_rapida).mean()
    pendiente_lenta = media_lenta - media_lenta.shift(ventana_lenta)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_rapido = tr.rolling(ventana_rapida).mean()

    distancia = media_rapida - close
    distancia_en_atr = distancia / atr_rapido.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media_lenta"] = media_lenta
    out["media_rapida"] = media_rapida
    out["pendiente_lenta"] = pendiente_lenta
    out["atr_rapido"] = atr_rapido
    out["distancia_en_atr"] = distancia_en_atr
    out["umbral_atr"] = profundidad_atr
    out["max_barras"] = max_barras
    return out


def generate_signals(df, ventana_lenta, ventana_rapida, profundidad_atr, max_barras):
    close = df["close"]
    ind = indicators(df, ventana_lenta, ventana_rapida, profundidad_atr, max_barras)

    media_lenta = ind["media_lenta"]
    media_rapida = ind["media_rapida"]
    pendiente_lenta = ind["pendiente_lenta"]
    distancia_en_atr = ind["distancia_en_atr"]

    regimen_alcista = (pendiente_lenta > 0) & (close > media_lenta)
    retroceso_valido = distancia_en_atr >= profundidad_atr
    estructura_intacta = close >= media_lenta

    condicion_entrada = regimen_alcista & retroceso_valido & estructura_intacta
    condicion_entrada = condicion_entrada.fillna(False)

    valid = media_lenta.notna() & media_rapida.notna() & distancia_en_atr.notna()
    condicion_entrada = condicion_entrada & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    barras_en_posicion = 0

    cond_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    media_rapida_arr = media_rapida.to_numpy()
    media_lenta_arr = media_lenta.to_numpy()

    for i in range(n):
        if in_position:
            barras_en_posicion += 1
            salida_recuperacion = (
                not np.isnan(media_rapida_arr[i]) and close_arr[i] > media_rapida_arr[i]
            )
            salida_estructura = (
                not np.isnan(media_lenta_arr[i]) and close_arr[i] < media_lenta_arr[i]
            )
            salida_tiempo = barras_en_posicion >= max_barras

            if salida_recuperacion or salida_estructura or salida_tiempo:
                exits.iloc[i] = True
                in_position = False
                barras_en_posicion = 0
        else:
            if i > 0 and cond_arr[i - 1]:
                entries.iloc[i] = True
                in_position = True
                barras_en_posicion = 0

    return entries, exits