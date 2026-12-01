import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_max_salida": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, barras_max_salida):
    """
    df_a = usdchf, df_b = usdjpy.
    Calcula retornos logarítmicos acumulados sobre una ventana móvil W para
    cada pata, el spread entre ambos acumulados y su z-score sobre la misma
    ventana. Todo se calcula solo con información hasta la barra actual
    (rolling, sin desplazamientos hacia el futuro).
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    cum_ret_a = log_ret_a.rolling(window=ventana, min_periods=ventana).sum()
    cum_ret_b = log_ret_b.rolling(window=ventana, min_periods=ventana).sum()

    spread = cum_ret_a - cum_ret_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=close_a.index)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b"] = log_ret_b
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["umbral_z"] = umbral_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, barras_max_salida):
    """
    Largo del spread = comprar usdchf y vender usdjpy.
    Corto del spread = vender usdchf y comprar usdjpy.

    Entrada larga: z-score cruza por debajo de -umbral_z (spread barato).
    Entrada corta: z-score cruza por encima de +umbral_z (spread caro).
    Salida: el z-score cruza cero, o se alcanza el máximo de
    barras_max_salida barras en la posición (lo que ocurra primero).

    Se implementa con una máquina de estados que recorre las barras en
    orden, usando únicamente el valor de z-score de la barra actual (ya
    calculado sobre datos hasta esa barra) y el estado de posición previo:
    de este modo las cuatro señales resultan mutuamente excluyentes en
    cada barra y no se usa información futura.
    """
    ind = indicators(df_a, df_b, ventana, umbral_z, barras_max_salida)
    z = ind["zscore"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= 0.0 or barras_en_posicion >= barras_max_salida:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= 0.0 or barras_en_posicion >= barras_max_salida:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto