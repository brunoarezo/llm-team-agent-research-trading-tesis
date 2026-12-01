import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
}


def _session_bar_index(idx):
    dates = pd.Series(idx.date, index=idx)
    return dates.groupby(dates).cumcount()


def indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(lookback, min_periods=lookback).mean()
    desv = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - media) / desv.replace(0.0, np.nan)

    bar_idx = _session_bar_index(common_idx)

    out = pd.DataFrame(index=common_idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["bar_idx"] = bar_idx
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, stop_z):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z)
    z = ind["z"]
    bar_idx = ind["bar_idx"]

    n = len(ind)
    idx = ind.index

    not_first_bar = bar_idx > 0

    # último bar de la sesión regular (siguiente bar pertenece a otra sesión, o es el último dato)
    is_last_bar = pd.Series(False, index=idx)
    if n > 1:
        next_bar_idx = bar_idx.shift(-1)
        is_last_bar.iloc[:-1] = (next_bar_idx.iloc[:-1].values == 0)
    if n > 0:
        is_last_bar.iloc[-1] = True

    raw_entry_long = (z < -entry_z) & not_first_bar & z.notna()
    raw_entry_short = (z > entry_z) & not_first_bar & z.notna()

    raw_exit_long = (z >= -exit_z) & z.notna()
    raw_exit_short = (z <= exit_z) & z.notna()

    raw_stop_long = (z <= -stop_z) & z.notna()
    raw_stop_short = (z >= stop_z) & z.notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread

    for i in range(n):
        salir_forzado_sesion = is_last_bar.iloc[i]

        if posicion == 1:
            # gestionar salida de largo: exit_z, stop, fin de sesión, o giro directo a corto
            girar_a_corto = raw_entry_short.iloc[i]
            salir = (
                raw_exit_long.iloc[i]
                or raw_stop_long.iloc[i]
                or salir_forzado_sesion
                or girar_a_corto
            )
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                # si el giro es por señal contraria fuerte y no es fin de sesión,
                # se cierra esta barra; la entrada nueva se evalúa en la barra siguiente
                # para no mezclar entrada+salida simultáneas del mismo lado del spread.
        elif posicion == -1:
            girar_a_largo = raw_entry_long.iloc[i]
            salir = (
                raw_exit_short.iloc[i]
                or raw_stop_short.iloc[i]
                or salir_forzado_sesion
                or girar_a_largo
            )
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0

        if posicion == 0 and not salir_forzado_sesion:
            if raw_entry_long.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
            elif raw_entry_short.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto