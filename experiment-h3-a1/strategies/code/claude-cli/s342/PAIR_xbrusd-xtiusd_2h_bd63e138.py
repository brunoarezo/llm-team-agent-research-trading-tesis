import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_stop": (2.0, 5.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, k_entrada, k_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # Diferencial en niveles de precio (ancla física del flete, no proporción)
    D = close_a - close_b

    # Mediana rodante y desviación absoluta media rodante (MAD), robustas a saltos puntuales
    mediana = D.rolling(ventana, min_periods=ventana).median()
    mad = (D - mediana).abs().rolling(ventana, min_periods=ventana).mean()

    dev = (D - mediana) / mad.replace(0.0, np.nan)
    dev_prev = dev.shift(1)

    out = pd.DataFrame(
        {
            "D": D,
            "mediana": mediana,
            "mad": mad,
            "dev": dev,
            "dev_prev": dev_prev,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, k_entrada, k_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, k_entrada, k_stop, hold_max)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    dev_vals = ind["dev"].to_numpy()
    devp_vals = ind["dev_prev"].to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    n = len(idx)
    for i in range(n):
        d = dev_vals[i]
        dp = devp_vals[i]
        if np.isnan(d) or np.isnan(dp):
            continue

        if position == 0:
            # Spread BARATO: comprar A (xbrusd), vender B (xtiusd).
            # Exige que el desvío no se haya ampliado respecto a la barra previa.
            if d < -k_entrada and d >= dp:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            # Spread CARO: operación inversa.
            elif d > k_entrada and d <= dp:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                convergencia = d >= 0.0
                tesis_refutada = d <= -k_stop
                tiempo_agotado = bars_in_pos >= hold_max
                if convergencia or tesis_refutada or tiempo_agotado:
                    salidas_largo.iat[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                convergencia = d <= 0.0
                tesis_refutada = d >= k_stop
                tiempo_agotado = bars_in_pos >= hold_max
                if convergencia or tesis_refutada or tiempo_agotado:
                    salidas_corto.iat[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto