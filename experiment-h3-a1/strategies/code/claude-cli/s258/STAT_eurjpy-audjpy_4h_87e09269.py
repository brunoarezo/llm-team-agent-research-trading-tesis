import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.0, 0.5, "float"),
    "k_stop": (2.5, 5.0, "float"),
    "mult_disp": (1.3, 3.0, "float"),
}


def indicators(df_a, df_b, n_ma, k_entrada, k_salida, k_stop, mult_disp):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=n_ma, min_periods=n_ma).mean()
    disp = spread.rolling(window=n_ma, min_periods=n_ma).std()

    z = (spread - media) / disp

    disp_mediana_250 = disp.rolling(window=250, min_periods=n_ma).median()
    ratio_disp = disp / disp_mediana_250
    ruptura_estructural = ratio_disp > mult_disp

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["disp"] = disp
    out["z"] = z
    out["disp_mediana_250"] = disp_mediana_250
    out["ratio_disp"] = ratio_disp
    out["ruptura_estructural"] = ruptura_estructural
    return out


def generate_signals(df_a, df_b, n_ma, k_entrada, k_salida, k_stop, mult_disp):
    ind = indicators(df_a, df_b, n_ma, k_entrada, k_salida, k_stop, mult_disp)
    z = ind["z"]
    ruptura = ind["ruptura_estructural"]

    valido = z.notna() & ~ruptura

    entradas_largo = valido & (z < -k_entrada)
    entradas_corto = valido & (z > k_entrada)

    # Salidas por reversión hacia la media (umbral próximo a cero)
    salida_por_reversion_larga = z >= -k_salida
    salida_por_reversion_corta = z <= k_salida

    # Salidas por invalidación: el desajuste se amplifica más allá del stop
    salida_por_stop_larga = z < -k_stop
    salida_por_stop_corta = z > k_stop

    salidas_largo = z.notna() & (salida_por_reversion_larga | salida_por_stop_larga)
    salidas_corto = z.notna() & (salida_por_reversion_corta | salida_por_stop_corta)

    # Asegurar exclusividad estricta entre las cuatro señales en la misma barra
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto