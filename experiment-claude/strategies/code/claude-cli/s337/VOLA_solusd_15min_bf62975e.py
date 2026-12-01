import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "contrac_umbral": (0.3, 0.9, "float"),
    "ma_filtro": (20, 150, "int"),
    "k_trail": (1.0, 5.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, n_canal, contrac_umbral, ma_filtro, k_trail, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo y mínimo del canal usando SOLO barras cerradas previas (excluye la actual)
    canal_max = high.rolling(n_canal).max().shift(1)
    canal_min = low.rolling(n_canal).min().shift(1)

    # Ancho relativo del canal
    ancho_rel = (canal_max - canal_min) / close.shift(1)

    # Mediana histórica (200 barras) del ancho relativo, también desplazada
    ancho_mediana = ancho_rel.rolling(200).median()

    # Contracción: ancho actual (de la barra previa) menor que umbral * mediana
    contraccion = ancho_rel < (contrac_umbral * ancho_mediana)
    # Se evalúa "hubo contracción en la barra previa" -> desplazamos una vez más
    contraccion_prev = contraccion.shift(1)

    # ATR(14) clásico, calculado con datos hasta la barra previa (para atr_entrada)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_prev = atr.shift(1)

    # Filtro de tendencia estructural
    sma_filtro = close.rolling(ma_filtro).mean()

    df_ind = pd.DataFrame(index=df.index)
    df_ind["canal_max"] = canal_max
    df_ind["canal_min"] = canal_min
    df_ind["ancho_rel"] = ancho_rel
    df_ind["ancho_mediana"] = ancho_mediana
    df_ind["contraccion_prev"] = contraccion_prev.astype(float)
    df_ind["atr_prev"] = atr_prev
    df_ind["sma_filtro"] = sma_filtro

    return df_ind


def generate_signals(df, n_canal, contrac_umbral, ma_filtro, k_trail, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_canal, contrac_umbral, ma_filtro, k_trail, hold_max)
    canal_max = ind["canal_max"]
    canal_min = ind["canal_min"]
    contraccion_prev = ind["contraccion_prev"]
    atr_prev = ind["atr_prev"]
    sma_filtro = ind["sma_filtro"]

    # Condición de entrada bruta (sin considerar si ya hay posición abierta)
    cond_ruptura = close > canal_max
    cond_contraccion = contraccion_prev == 1.0
    cond_tendencia = close > sma_filtro

    entrada_bruta = (
        cond_ruptura.fillna(False)
        & cond_contraccion.fillna(False)
        & cond_tendencia.fillna(False)
    ).to_numpy()

    canal_min_arr = canal_min.to_numpy()
    atr_prev_arr = atr_prev.to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_desde_entrada = 0
    atr_entrada = np.nan
    max_close_desde_entrada = -np.inf

    for i in range(n):
        if not en_posicion:
            if entrada_bruta[i] and not np.isnan(atr_prev_arr[i]):
                entries[i] = True
                en_posicion = True
                barras_desde_entrada = 0
                atr_entrada = atr_prev_arr[i]
                max_close_desde_entrada = close_arr[i]
        else:
            barras_desde_entrada += 1
            if close_arr[i] > max_close_desde_entrada:
                max_close_desde_entrada = close_arr[i]

            trailing_stop = max_close_desde_entrada - k_trail * atr_entrada
            salida_trailing = close_arr[i] < trailing_stop

            nivel_min = canal_min_arr[i]
            salida_ruptura_fallida = (not np.isnan(nivel_min)) and (close_arr[i] < nivel_min)

            salida_tiempo = barras_desde_entrada >= hold_max

            if salida_trailing or salida_ruptura_fallida or salida_tiempo:
                exits[i] = True
                en_posicion = False
                barras_desde_entrada = 0
                atr_entrada = np.nan
                max_close_desde_entrada = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits