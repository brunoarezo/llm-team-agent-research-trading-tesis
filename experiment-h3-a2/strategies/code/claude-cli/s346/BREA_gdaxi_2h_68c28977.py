import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (10, 60, "int"),
    "n_corto": (3, 15, "int"),
    "n_largo": (20, 80, "int"),
    "comp_umbral": (0.4, 0.95, "float"),
    "n_salida": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_donchian, n_corto, n_largo, comp_umbral, n_salida):
    tr = _true_range(df)

    rango_corto = tr.rolling(n_corto, min_periods=n_corto).mean()
    rango_largo = tr.rolling(n_largo, min_periods=n_largo).mean()
    ratio_compresion = rango_corto / rango_largo

    donchian_high = df["high"].rolling(n_donchian, min_periods=n_donchian).max().shift(1)
    donchian_low_salida = df["low"].rolling(n_salida, min_periods=n_salida).min().shift(1)

    # Compresion medida en la barra ANTERIOR a la posible ruptura
    ratio_compresion_prev = ratio_compresion.shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["rango_corto"] = rango_corto
    out["rango_largo"] = rango_largo
    out["ratio_compresion"] = ratio_compresion
    out["ratio_compresion_prev"] = ratio_compresion_prev
    out["donchian_high"] = donchian_high
    out["donchian_low_salida"] = donchian_low_salida

    return out


def generate_signals(df, n_donchian, n_corto, n_largo, comp_umbral, n_salida):
    ind = indicators(df, n_donchian, n_corto, n_largo, comp_umbral, n_salida)

    ruptura = df["close"] > ind["donchian_high"]
    compresion_previa = ind["ratio_compresion_prev"] < comp_umbral

    entradas = (ruptura & compresion_previa).fillna(False)

    salida_donchian = df["close"] < ind["donchian_low_salida"]
    salida_donchian = salida_donchian.fillna(False)

    # Salida por tiempo maximo en posicion
    max_bars = n_donchian  # limite temporal ligado al propio horizonte de ruptura
    entradas_idx = np.where(entradas.values)[0]
    salida_tiempo = np.zeros(len(df), dtype=bool)

    en_posicion = False
    barras_en_pos = 0
    salidas = np.zeros(len(df), dtype=bool)

    entradas_arr = entradas.values
    salida_donch_arr = salida_donchian.values

    for i in range(len(df)):
        if en_posicion:
            barras_en_pos += 1
            if salida_donch_arr[i] or barras_en_pos >= max_bars:
                salidas[i] = True
                en_posicion = False
                barras_en_pos = 0

        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas