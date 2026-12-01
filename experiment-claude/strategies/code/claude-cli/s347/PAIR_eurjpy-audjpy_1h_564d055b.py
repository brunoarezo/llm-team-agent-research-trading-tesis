import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (6, 120, "int"),
}


def _sesion_valida(index):
    horas = index.hour
    return (horas >= 7) & (horas <= 20)


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / std

    sesion_ok = pd.Series(_sesion_valida(idx), index=idx)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "std": std,
            "z": z,
            "sesion_ok": sesion_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]
    sesion_ok = ind["sesion_ok"]
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    sesion_vals = sesion_ok.values
    valido = ~np.isnan(z_vals)

    for i in range(len(idx)):
        if not valido[i]:
            continue

        zv = z_vals[i]

        if posicion == 0:
            if sesion_vals[i]:
                if zv < -entry_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zv > entry_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if abs(zv) < exit_z:
                salir = True
            elif abs(zv) > stop_z:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto