import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (40, 300, "int"),
    "n_rapido": (10, 80, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_residuo(df_a, df_b, n_lento, n_rapido):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    log_spread = np.log(close_a.loc[idx]) - np.log(close_b.loc[idx])

    media_lenta = log_spread.rolling(window=n_lento, min_periods=n_lento).mean()
    residuo = log_spread - media_lenta

    std_rapida = residuo.rolling(window=n_rapido, min_periods=n_rapido).std()
    mediana_std_lenta = std_rapida.rolling(window=n_lento, min_periods=n_lento).median()

    return log_spread, media_lenta, residuo, std_rapida, mediana_std_lenta


def indicators(df_a, df_b, n_lento, n_rapido, k, hold_max):
    log_spread, media_lenta, residuo, std_rapida, mediana_std_lenta = _spread_residuo(
        df_a, df_b, n_lento, n_rapido
    )

    banda_superior = k * std_rapida
    banda_inferior = -k * std_rapida
    volatilidad_activa = std_rapida > mediana_std_lenta

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["media_lenta"] = media_lenta
    out["residuo"] = residuo
    out["std_rapida"] = std_rapida
    out["mediana_std_lenta"] = mediana_std_lenta
    out["banda_superior"] = banda_superior
    out["banda_inferior"] = banda_inferior
    out["volatilidad_activa"] = volatilidad_activa
    return out


def generate_signals(df_a, df_b, n_lento, n_rapido, k, hold_max):
    log_spread, media_lenta, residuo, std_rapida, mediana_std_lenta = _spread_residuo(
        df_a, df_b, n_lento, n_rapido
    )

    banda_superior = k * std_rapida
    banda_inferior = -k * std_rapida
    volatilidad_activa = std_rapida > mediana_std_lenta

    valido = residuo.notna() & std_rapida.notna() & mediana_std_lenta.notna()

    barato = valido & volatilidad_activa & (residuo < banda_inferior)
    caro = valido & volatilidad_activa & (residuo > banda_superior)

    n = len(residuo)
    entradas_largo = pd.Series(False, index=residuo.index)
    salidas_largo = pd.Series(False, index=residuo.index)
    entradas_corto = pd.Series(False, index=residuo.index)
    salidas_corto = pd.Series(False, index=residuo.index)

    residuo_vals = residuo.values
    barato_vals = barato.values
    caro_vals = caro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        r = residuo_vals[i]
        r_valido = not np.isnan(r)

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (r_valido and r >= 0) or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (r_valido and r <= 0) or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto