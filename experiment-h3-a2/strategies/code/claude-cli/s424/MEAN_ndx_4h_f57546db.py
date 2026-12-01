import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_tendencia": (40, 150, "int"),
    "sma_corta": (5, 30, "int"),
    "k_atr": (0.5, 2.2, "float"),
    "max_hold": (4, 24, "int"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, sma_tendencia, sma_corta, k_atr, max_hold):
    close = df["close"]

    sma_tend = close.rolling(sma_tendencia, min_periods=sma_tendencia).mean()
    sma_tend_prev = sma_tend.shift(sma_tendencia // 2)
    sma_corta_ma = close.rolling(sma_corta, min_periods=sma_corta).mean()
    atr14 = _atr(df, 14)

    dislocacion = sma_corta_ma - close
    umbral_entrada = k_atr * atr14
    umbral_invalidacion = 2 * k_atr * atr14

    min_corto = close.rolling(sma_corta, min_periods=sma_corta).min()
    es_minimo = (close <= min_corto).astype(float)

    estructura_alcista = (close > sma_tend) & (sma_tend > sma_tend_prev)

    out = pd.DataFrame({
        "sma_tendencia": sma_tend,
        "sma_tendencia_prev": sma_tend_prev,
        "sma_corta": sma_corta_ma,
        "atr14": atr14,
        "dislocacion": dislocacion,
        "umbral_entrada": umbral_entrada,
        "umbral_invalidacion": umbral_invalidacion,
        "es_minimo_corto": es_minimo,
        "estructura_alcista": estructura_alcista.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, sma_tendencia, sma_corta, k_atr, max_hold):
    close = df["close"]
    ind = indicators(df, sma_tendencia, sma_corta, k_atr, max_hold)

    estructura_alcista = ind["estructura_alcista"] > 0.5
    dislocacion_suficiente = ind["dislocacion"] >= ind["umbral_entrada"]
    es_minimo = ind["es_minimo_corto"] > 0.5

    señal_entrada_cruda = estructura_alcista & dislocacion_suficiente & es_minimo
    señal_entrada_cruda = señal_entrada_cruda.fillna(False)

    invalidacion_cruda = (ind["dislocacion"] > ind["umbral_invalidacion"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entrada_arr = señal_entrada_cruda.to_numpy()
    invalidacion_arr = invalidacion_cruda.to_numpy()
    close_arr = close.to_numpy()
    sma_corta_arr = ind["sma_corta"].to_numpy()

    for i in range(n):
        if not en_posicion:
            if entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            objetivo_alcanzado = (not np.isnan(sma_corta_arr[i])) and (close_arr[i] > sma_corta_arr[i])
            tiempo_agotado = barras_en_posicion >= max_hold
            invalidado = invalidacion_arr[i]

            if objetivo_alcanzado or tiempo_agotado or invalidado:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s