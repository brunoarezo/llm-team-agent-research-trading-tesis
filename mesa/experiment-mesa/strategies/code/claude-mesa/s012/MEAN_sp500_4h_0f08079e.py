import numpy as np
import pandas as pd

# PARAM_SPACE:
#   k_sigma: multiplicador de la desviacion tipica del desplazamiento m_d.
#            Grilla recortada deliberadamente a 1.0-1.6 (no hasta 1.9) para
#            mantener el aforo de señales por encima del piso de operaciones.
#   n_dias:  ventana (en jornadas de 16:00, excluyendo la jornada actual)
#            usada para estimar s_d = sigma de m_d.
PARAM_SPACE = {
    "k_sigma": (1.0, 1.6, "float"),
    "n_dias": (4, 24, "int"),
}


def _hour_series(df):
    return pd.Series(df.index.hour, index=df.index)


def indicators(df, k_sigma, n_dias):
    close = df["close"]
    hour = _hour_series(df)

    is_2000 = hour == 20
    is_1600 = hour == 16

    # Ultimo cierre conocido en una barra de las 20:00 (solo pasado, ffill).
    close_20 = close.where(is_2000)
    close_20_ff = close_20.ffill()

    # Desplazamiento desde el ultimo cierre de 20:00 hasta la barra actual.
    # En las barras de 16:00, close_20_ff es el cierre de la jornada previa,
    # porque el de HOY (20:00 de hoy) todavia no ocurrio.
    m = close / close_20_ff - 1.0

    # Subserie compacta solo con las observaciones diarias relevantes (16:00).
    m_16 = m.where(is_1600).dropna()

    # s_d: sigma de m sobre las n_dias jornadas ANTERIORES a d (excluida d).
    s_16 = m_16.shift(1).rolling(window=n_dias, min_periods=n_dias).std(ddof=0)

    s = pd.Series(np.nan, index=df.index)
    s.loc[s_16.index] = s_16.values

    threshold = -k_sigma * s

    out = pd.DataFrame(
        {
            "m": m,
            "s": s,
            "threshold": threshold,
            "is_1600": is_1600.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_sigma, n_dias):
    ind = indicators(df, k_sigma, n_dias)
    hour = _hour_series(df)

    is_1600 = hour == 16
    m = ind["m"]
    s = ind["s"]

    valid = is_1600 & s.notna() & (s > 0)
    cond = m < (-k_sigma * s)
    entries = (valid & cond).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_pos = np.flatnonzero(entries.values)
    if entry_pos.size > 0:
        # Tenencia FIJA de 13 barras (16:00 d -> 20:00 d+2 en una grilla sin
        # huecos). Si falta una barra, el desplazamiento posicional cae
        # naturalmente en la siguiente barra operable existente.
        exit_pos = entry_pos + 13
        exit_pos = exit_pos[exit_pos < n]

        hours_arr = df.index.hour.values
        # Si la salida cae en una barra de las 00:00, se posterga a la de
        # las 04:00 (siguiente fila).
        lands_midnight = hours_arr[exit_pos] == 0
        exit_pos = np.where(
            lands_midnight,
            np.minimum(exit_pos + 1, n - 1),
            exit_pos,
        )

        exits.iloc[exit_pos] = True

    return entries, exits