import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (6, 72, "int"),
}


def _london_ny_overlap(index):
    # Solape Londres-Nueva York en hora UTC del índice: 12:00-16:00 UTC.
    hours = index.hour
    return (hours >= 12) & (hours < 16)


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a - log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv

    en_ventana = pd.Series(_london_ny_overlap(s.index), index=s.index)

    out = pd.DataFrame(
        {
            "spread": s,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
            "en_ventana_overlap": en_ventana,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max)
    z = ind["z"]
    en_ventana = ind["en_ventana_overlap"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    ventana_vals = en_ventana.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        valido = not np.isnan(zv)

        if posicion == 0:
            if valido and ventana_vals[i]:
                if zv < -z_entry:
                    entradas_largo_arr[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zv > z_entry:
                    entradas_corto_arr[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = valido and (abs(zv) < z_exit)
            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto