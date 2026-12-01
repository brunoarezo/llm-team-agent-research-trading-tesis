import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (40, 220, "int"),
    "caida_bars": (2, 8, "int"),
    "z_entrada": (1.2, 3.5, "float"),
    "ma_corto": (8, 35, "int"),
    "max_hold": (5, 26, "int"),
}

# Media móvil larga fija que define la "estructura" del índice (no es libre:
# no se optimiza, solo sirve de filtro de contexto estructural).
MA_LARGO_FIJA = 100


def indicators(df, vol_window, caida_bars, z_entrada, ma_corto, max_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad de la barra (desvío std de los retornos log de las últimas vol_window barras)
    sigma = log_ret.rolling(vol_window, min_periods=vol_window).std()

    # Caída acumulada (suma de retornos log) en las últimas caida_bars barras
    caida_acum = log_ret.rolling(caida_bars, min_periods=caida_bars).sum()

    # Umbral de caída en unidades de sigma, escalado por raíz(caida_bars)
    umbral_caida = -z_entrada * sigma * math.sqrt(caida_bars)

    # Score: qué tan por debajo del umbral está la caída (positivo => dislocación)
    score_dislocacion = umbral_caida - caida_acum

    ma_corto_serie = close.rolling(ma_corto, min_periods=ma_corto).mean()
    ma_largo_serie = close.rolling(MA_LARGO_FIJA, min_periods=MA_LARGO_FIJA).mean()

    dist_sobre_ma_largo = close - ma_largo_serie
    dist_sobre_ma_corto = close - ma_corto_serie

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["caida_acum"] = caida_acum
    out["umbral_caida"] = umbral_caida
    out["score_dislocacion"] = score_dislocacion
    out["ma_corto"] = ma_corto_serie
    out["ma_largo"] = ma_largo_serie
    out["dist_sobre_ma_largo"] = dist_sobre_ma_largo
    out["dist_sobre_ma_corto"] = dist_sobre_ma_corto

    return out


def generate_signals(df, vol_window, caida_bars, z_entrada, ma_corto, max_hold):
    ind = indicators(df, vol_window, caida_bars, z_entrada, ma_corto, max_hold)

    close = df["close"]

    condicion_caida = ind["caida_acum"] < ind["umbral_caida"]
    condicion_estructura = close > ind["ma_largo"]

    datos_validos = (
        ind["sigma"].notna()
        & ind["caida_acum"].notna()
        & ind["ma_largo"].notna()
        & ind["ma_corto"].notna()
    )

    entries = condicion_caida & condicion_estructura & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_corto_arr = ind["ma_corto"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            recupero_ma = (not np.isnan(ma_corto_arr[i])) and close_arr[i] >= ma_corto_arr[i]
            agoto_tiempo = barras_en_posicion >= max_hold

            if recupero_ma or agoto_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
            continue

        if entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits