import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (0.5, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (10, 100, "int"),
    "umbral_stop": (2.5, 5.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno logarítmico de cada pata frente a su propio precio de hace
    # `ventana` barras (normalización causal, sin usar datos futuros).
    p_a = np.log(close_a / close_a.shift(ventana))
    p_b = np.log(close_b / close_b.shift(ventana))

    spread = p_a - p_b

    # Media y desviación del spread sobre las últimas `ventana` barras
    # (rolling trailing, right-aligned por defecto en pandas).
    mu = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()

    sigma_safe = sigma.replace(0.0, np.nan)
    zscore = (spread - mu) / sigma_safe

    out = pd.DataFrame(index=df_a.index)
    out["p_a"] = p_a
    out["p_b"] = p_b
    out["spread"] = spread
    out["mu"] = mu
    out["sigma"] = sigma
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, umbral_stop)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            # Spread barato: largo audusd / corto nzdusd
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # Spread caro: corto audusd / largo nzdusd
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = abs(zi) < umbral_salida
            timed_out = bars_in_pos >= barras_max
            regime_break = abs(zi) > umbral_stop

            if reverted or timed_out or regime_break:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto