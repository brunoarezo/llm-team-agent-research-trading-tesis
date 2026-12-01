import pandas as pd
import numpy as np

# =====================================================================
# Oro 4h: el muro de oferta que rechazo j asaltos en el tramo reciente
# y cede al cierre
# =====================================================================
#
# L se calcula sobre el tramo VIEJO de la ventana (O), los asaltos y la
# condicion de "muro intacto" se miden sobre el tramo RECIENTE (R), de
# modo que ambos ejes usan presupuestos de barras distintos dentro de
# la misma ventana de m barras y no compiten entre si.

PARAM_SPACE = {
    "m": (8, 30, "int"),     # tamano total de la ventana O+R (sugerido 12/18/24)
    "j": (0, 5, "int"),      # asaltos minimos exigidos en el tramo reciente R
    "hold": (4, 15, "int"),  # tenencia objetivo por tiempo, debajo del tope duro de 16
}

# Constantes fijas del diseno (no son parametros libres: no escalan
# posicion ni redefinen la logica de entrada/salida de forma arbitraria,
# estan fijadas por el razonamiento de la idea).
_ASSAULT_THRESH = 0.9975   # una barra de R "asalta" el muro si high >= L*0.9975
_INVALIDATION_BAND = 0.998  # invalidacion con banda: close < L*0.998
_HARD_CAP = 16              # tope duro de tenencia en barras


def indicators(df, m, j, hold):
    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    half = m // 2          # tamano del tramo reciente R
    older = m - half        # tamano del tramo viejo O

    # L = maximo de los high sobre el tramo O = barras t-m .. t-m/2-1.
    # rolling(older).max() evaluado en el indice (t-half-1) da el maximo
    # sobre esas 'older' barras; shift(half+1) traslada ese valor al
    # indice t, usando solo informacion ya conocida en t.
    L = high.rolling(older).max().shift(half + 1)

    # Maximo de los cierres sobre el tramo R = barras t-half .. t-1.
    max_close_R = close.rolling(half).max().shift(1)

    # Conteo de asaltos en R: barras con high >= L*0.9975 y close < L.
    # Se recorre k=1..half (siempre mirando hacia atras, nunca al futuro)
    # comparando cada barra retrasada contra el L vigente en t.
    assaults_count = pd.Series(0.0, index=df.index)
    for k in range(1, half + 1):
        hi_k = high.shift(k)
        cl_k = close.shift(k)
        is_assault = (hi_k >= L * _ASSAULT_THRESH) & (cl_k < L)
        assaults_count = assaults_count + is_assault.astype(float)

    # Muro intacto durante todo R: ningun cierre de R supera L.
    wall_held = (max_close_R < L).astype(float)

    # Ruptura al cierre de la barra actual t, con cierre alcista propio.
    breakout = ((close > L) & (close > open_)).astype(float)

    out = pd.DataFrame(
        {
            "L": L,
            "max_close_R": max_close_R,
            "assaults_count": assaults_count,
            "wall_held": wall_held,
            "breakout": breakout,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, j, hold):
    ind = indicators(df, m, j, hold)

    L = ind["L"]
    wall_held = ind["wall_held"] > 0.5
    assaults_count = ind["assaults_count"]
    breakout = ind["breakout"] > 0.5

    hours = df.index.hour

    cond1 = wall_held                    # (1) el muro aguanto todo R
    cond2 = assaults_count >= j          # (2) al menos j asaltos en R
    cond3 = breakout                     # (3) ruptura con cierre alcista
    cond4 = hours != 0                   # (4) hora de broker operable

    raw_entry = cond1 & cond2 & cond3 & cond4 & L.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = df["close"].to_numpy()
    hours_v = np.asarray(hours)
    raw_entry_v = raw_entry.to_numpy()
    L_v = L.to_numpy()

    in_position = False
    entry_idx = -1
    entry_L = np.nan

    i = 0
    while i < n:
        if not in_position:
            if raw_entry_v[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_L = L_v[i]
        else:
            bars_held = i - entry_idx
            time_exit = bars_held >= hold
            invalid_exit = close_v[i] < entry_L * _INVALIDATION_BAND
            hard_exit = bars_held >= _HARD_CAP

            if time_exit or invalid_exit or hard_exit:
                exit_i = i
                # si la barra de salida es la de 00:00 (no operable),
                # se posterga al cierre de la siguiente barra (04:00).
                if hours_v[exit_i] == 0 and exit_i + 1 < n:
                    exit_i = exit_i + 1

                if exit_i < n:
                    exits.iloc[exit_i] = True

                in_position = False
                entry_idx = -1
                entry_L = np.nan

                if exit_i > i:
                    i = exit_i

        i += 1

    return entries, exits