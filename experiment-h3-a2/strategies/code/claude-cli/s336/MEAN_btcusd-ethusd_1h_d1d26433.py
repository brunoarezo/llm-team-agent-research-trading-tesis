import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (12, 240, "int"),
}


def _session_mask(index):
    hora = index.hour
    hora_ini = 0
    hora_fin = 7
    return (hora >= hora_ini) & (hora < hora_fin)


def indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_window, min_periods=z_window).mean()
    desv = spread.rolling(window=z_window, min_periods=z_window).std(ddof=0)

    z = (spread - media) / desv.replace(0, np.nan)

    en_ventana = pd.Series(_session_mask(spread.index), index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]
    en_ventana = ind["en_ventana"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    ventana_vals = en_ventana.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]
        if np.isnan(zv):
            if posicion == 0:
                continue

        if posicion == 0:
            if not np.isnan(zv) and ventana_vals[i]:
                if zv < -z_entry:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zv > z_entry:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if not np.isnan(zv):
                if posicion == 1:
                    if abs(zv) < z_exit:
                        salir = True
                    elif zv < -z_stop:
                        salir = True
                elif posicion == -1:
                    if abs(zv) < z_exit:
                        salir = True
                    elif zv > z_stop:
                        salir = True

            if not salir and barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto