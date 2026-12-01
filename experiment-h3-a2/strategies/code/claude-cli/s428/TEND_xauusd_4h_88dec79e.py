import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (15, 60, "int"),
    "ma_lenta": (100, 250, "int"),
    "pullback_barras": (2, 6, "int"),
    "pullback_atr_max": (1.0, 3.0, "float"),
    "trail_atr": (2.0, 5.0, "float"),
}


def indicators(df, ma_rapida, ma_lenta, pullback_barras, pullback_atr_max, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(ma_rapida).mean()
    atr_prev = atr.shift(1)

    # Maximo de high en las pullback_barras barras anteriores (t-pullback_barras .. t-1)
    H = high.shift(1).rolling(pullback_barras).max()

    # Minimo de low desde la barra de H hasta t: aproximamos con el minimo de low
    # en la misma ventana de pullback_barras barras anteriores mas la barra actual,
    # sin usar informacion futura: usamos low desde t-pullback_barras hasta t-1 y
    # lo comparamos tambien con low[t] (ya conocido al cierre de t).
    L_prev_window = low.shift(1).rolling(pullback_barras).min()
    L = pd.concat([L_prev_window, low], axis=1).min(axis=1)

    retroceso = H - L

    # Maximo de cierres de las pullback_barras barras anteriores (sin incluir t)
    max_close_prev = close.shift(1).rolling(pullback_barras).max()

    ind = pd.DataFrame(index=df.index)
    ind["sma_rapida"] = sma_rapida
    ind["sma_lenta"] = sma_lenta
    ind["atr"] = atr
    ind["atr_prev"] = atr_prev
    ind["H"] = H
    ind["L"] = L
    ind["retroceso"] = retroceso
    ind["max_close_prev"] = max_close_prev
    ind["retroceso_atr"] = retroceso / atr_prev
    return ind


def generate_signals(df, ma_rapida, ma_lenta, pullback_barras, pullback_atr_max, trail_atr):
    close = df["close"]

    ind = indicators(df, ma_rapida, ma_lenta, pullback_barras, pullback_atr_max, trail_atr)

    tendencia_alineada = (close > ind["sma_rapida"]) & (ind["sma_rapida"] > ind["sma_lenta"])

    retroceso_valido = (ind["retroceso_atr"] >= 0.4) & (ind["retroceso_atr"] <= pullback_atr_max)

    absorcion = close > ind["max_close_prev"]

    valid = ind["atr_prev"].notna() & ind["H"].notna() & ind["L"].notna() & ind["max_close_prev"].notna()

    entradas = (tendencia_alineada & retroceso_valido & absorcion & valid).fillna(False)

    # Salida: trailing sobre el maximo de cierres desde la entrada (en ATR),
    # o perdida de estructura (close < sma_rapida). Se calcula secuencialmente
    # porque el "maximo desde la entrada" depende del estado de la posicion,
    # que no puede expresarse como una ventana fija.
    n = len(df)
    close_vals = close.to_numpy()
    sma_rapida_vals = ind["sma_rapida"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entradas_vals = entradas.to_numpy()

    exits_vals = np.zeros(n, dtype=bool)

    en_posicion = False
    max_close_desde_entrada = -np.inf

    for i in range(n):
        if en_posicion:
            if close_vals[i] > max_close_desde_entrada:
                max_close_desde_entrada = close_vals[i]

            atr_i = atr_vals[i]
            trailing_stop = (
                max_close_desde_entrada - trail_atr * atr_i
                if not np.isnan(atr_i)
                else -np.inf
            )

            perdida_estructura = (
                close_vals[i] < sma_rapida_vals[i]
                if not np.isnan(sma_rapida_vals[i])
                else False
            )
            trailing_hit = close_vals[i] < trailing_stop

            if trailing_hit or perdida_estructura:
                exits_vals[i] = True
                en_posicion = False
                max_close_desde_entrada = -np.inf
                continue

        if (not en_posicion) and entradas_vals[i]:
            en_posicion = True
            max_close_desde_entrada = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entradas, exits