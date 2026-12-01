import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (60, 500, "int"),
    "entry_z": (1.0, 4.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "ventana_h": (2, 14, "int"),
    "hold_max": (10, 200, "int"),
}

_HORA_INI_UTC = 0  # inicio de la ventana de baja participacion del WTI (sesion asiatica), en UTC


def indicators(df_a, df_b, lookback, entry_z, exit_z, ventana_h, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    min_periods = max(10, lookback // 4)
    media = spread.rolling(lookback, min_periods=min_periods).mean()
    desv = spread.rolling(lookback, min_periods=min_periods).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    hora = pd.Series(spread.index.hour, index=spread.index)
    fin_ventana = (_HORA_INI_UTC + ventana_h) % 24
    if _HORA_INI_UTC < fin_ventana:
        en_ventana = (hora >= _HORA_INI_UTC) & (hora < fin_ventana)
    else:
        en_ventana = (hora >= _HORA_INI_UTC) | (hora < fin_ventana)

    out = pd.DataFrame({
        "spread": spread,
        "media": media,
        "desv": desv,
        "z": z,
        "hora": hora,
        "en_ventana": en_ventana,
    })
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, ventana_h, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, ventana_h, hold_max)

    z = ind["z"]
    z_prev = z.shift(1)
    en_ventana = ind["en_ventana"]
    valido = z.notna() & z_prev.notna()

    cruce_abajo = (z <= -entry_z) & (z_prev > -entry_z)
    cruce_arriba = (z >= entry_z) & (z_prev < entry_z)

    entradas_largo = (cruce_abajo & en_ventana & valido).fillna(False)
    entradas_corto = (cruce_arriba & en_ventana & valido).fillna(False)

    # Exclusividad explicita por construccion (defensivo: con entry_z > 0
    # cruce_abajo y cruce_arriba no pueden coincidir nunca).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    convergencia = (z.abs() <= exit_z) & z.notna()

    # Salida forzosa hold_max barras despues de cada entrada (solo mira
    # hacia atras: desplaza la señal de entrada hacia adelante en el tiempo).
    timeout_largo = entradas_largo.shift(hold_max).fillna(False).astype(bool)
    timeout_corto = entradas_corto.shift(hold_max).fillna(False).astype(bool)

    salidas_largo = (convergencia | timeout_largo).fillna(False)
    salidas_corto = (convergencia | timeout_corto).fillna(False)

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto