import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _sesion_valida(index):
    # Horas UTC de solape Londres-Nueva York (13:00-17:00) o sesión de Tokio
    # (00:00-08:00). Filtro con razón económica: horario de ejecución de
    # cobertura corporativa, excluyendo madrugada de baja liquidez.
    horas = index.hour
    overlap_ldn_ny = (horas >= 13) & (horas < 17)
    tokio = (horas >= 0) & (horas < 8)
    return overlap_ldn_ny | tokio


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"]
    b = df_b.loc[idx, "close"]

    spread = np.log(a) - np.log(b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)

    sesion_ok = pd.Series(_sesion_valida(idx), index=idx)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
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

    n = len(z)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    z_vals = z.values
    sesion_vals = sesion_ok.values

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = sesion_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if ok and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ok and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or abs(zi) > stop_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or abs(zi) > stop_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto