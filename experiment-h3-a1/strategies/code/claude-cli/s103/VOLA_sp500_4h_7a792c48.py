import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 15, "int"),
    "n_largo": (30, 100, "int"),
    "umbral_compresion": (0.3, 0.85, "float"),
    "n_canal": (10, 60, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_corto, n_largo, umbral_compresion, n_canal, stop_atr):
    tr = _true_range(df)

    atr_corto = tr.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_largo = tr.rolling(window=n_largo, min_periods=n_largo).mean()

    ratio_vol = atr_corto / atr_largo

    regimen_compresion = ratio_vol < umbral_compresion

    # Máximo de los n_canal cierres anteriores, excluyendo la barra actual
    max_canal = df["close"].shift(1).rolling(window=n_canal, min_periods=n_canal).max()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_vol"] = ratio_vol
    out["regimen_compresion"] = regimen_compresion.astype(float)
    out["max_canal"] = max_canal
    return out


def generate_signals(df, n_corto, n_largo, umbral_compresion, n_canal, stop_atr):
    n_salida = max(1, n_canal // 3)
    hold_max = n_largo * 3

    ind = indicators(df, n_corto, n_largo, umbral_compresion, n_canal, stop_atr)

    regimen_compresion = ind["regimen_compresion"].fillna(0).astype(bool)
    atr_largo = ind["atr_largo"]
    max_canal = ind["max_canal"]

    # Régimen de compresión evaluado en la barra ANTERIOR
    compresion_prev = regimen_compresion.shift(1).fillna(False)

    close = df["close"]

    # Ruptura al alza sobre el canal previo (ya excluye barra actual)
    ruptura = close > max_canal

    entradas = (compresion_prev & ruptura).fillna(False)

    # Mínimo de los n_salida cierres anteriores, excluyendo barra actual
    min_salida = close.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0
    max_desde_entrada = -np.inf

    close_vals = close.values
    min_salida_vals = min_salida.values
    atr_largo_vals = atr_largo.values
    entradas_vals = entradas.values

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            salida_canal = (not np.isnan(min_salida_vals[i])) and close_vals[i] < min_salida_vals[i]

            atr_l = atr_largo_vals[i]
            salida_stop = False
            if not np.isnan(atr_l):
                salida_stop = (max_desde_entrada - close_vals[i]) > (stop_atr * atr_l)

            salida_tiempo = barras_en_pos >= hold_max

            if salida_canal or salida_stop or salida_tiempo:
                exits[i] = True
                en_posicion = False
                barras_en_pos = 0
                max_desde_entrada = -np.inf
                continue

        if (not en_posicion) and entradas_vals[i]:
            en_posicion = True
            barras_en_pos = 0
            max_desde_entrada = close_vals[i]

    exits_series = pd.Series(exits, index=df.index)

    return entradas.fillna(False), exits_series