import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 4, "int"),
    "contrac": (0.6, 1.1, "float"),
    "atr_n": (5, 20, "int"),
    "tendencia_n": (30, 120, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, n_down, contrac, atr_n, tendencia_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rango = high - low
    rango_medio = rango.rolling(atr_n).mean()

    bajista = (close < open_).astype(int)
    # número de cierres bajistas consecutivos terminando en la barra actual
    racha_bajista = bajista.groupby((bajista != bajista.shift()).cumsum()).cumcount() + 1
    racha_bajista = racha_bajista.where(bajista == 1, 0)

    rango_prev = rango.shift(1)
    rango_contrae = (rango < rango_prev) & (rango < contrac * rango_medio)

    # volumen promedio de las n_down barras previas a la secuencia (excluyendo
    # las propias barras de la racha, se aproxima con la media de las n_down
    # barras justo anteriores a la barra actual, desplazada n_down)
    vol_prev_media = volume.shift(n_down).rolling(n_down).mean()
    vol_actual_bajo = volume < vol_prev_media

    ma_tendencia = close.rolling(tendencia_n).mean()

    # máximo de la secuencia bajista de n_down barras (incluye la barra actual)
    max_secuencia = high.rolling(n_down).max()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["racha_bajista"] = racha_bajista
    out["rango_contrae"] = rango_contrae.astype(float)
    out["vol_prev_media"] = vol_prev_media
    out["vol_actual_bajo"] = vol_actual_bajo.astype(float)
    out["ma_tendencia"] = ma_tendencia
    out["max_secuencia"] = max_secuencia
    return out


def generate_signals(df, n_down, contrac, atr_n, tendencia_n, hold_max):
    ind = indicators(df, n_down, contrac, atr_n, tendencia_n, hold_max)
    close = df["close"]
    high = df["high"]

    racha_ok = ind["racha_bajista"] >= n_down
    rango_contrae = ind["rango_contrae"] == 1.0
    vol_bajo = ind["vol_actual_bajo"] == 1.0
    sesgo_alcista = close > ind["ma_tendencia"]

    entradas = (racha_ok & rango_contrae & vol_bajo & sesgo_alcista).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_pos = False
    barras_en_pos = 0
    nivel_salida = np.nan

    entradas_arr = entradas.to_numpy()
    close_arr = close.to_numpy()
    max_secuencia_arr = ind["max_secuencia"].to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_pos:
            barras_en_pos += 1
            if close_arr[i] > nivel_salida or barras_en_pos >= hold_max:
                salidas_arr[i] = True
                en_pos = False
                barras_en_pos = 0
                nivel_salida = np.nan

        if not en_pos and entradas_arr[i]:
            en_pos = True
            barras_en_pos = 0
            nivel_salida = max_secuencia_arr[i]

    salidas = pd.Series(salidas_arr, index=df.index)
    return entradas, salidas