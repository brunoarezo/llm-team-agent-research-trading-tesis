import numpy as np
import pandas as pd

# Hora del índice (hora de CIERRE de la barra) que corresponde a la primera
# barra de la sesión de Londres (barra 07:00-08:00 UTC en horario estándar).
# No es un parámetro libre: es un hecho de calendario del mercado, no algo
# que deba optimizarse.
HORA_APERTURA = 8

PARAM_SPACE = {
    "k_desp": (0.3, 2.0, "float"),
    "frac_absorcion": (0.3, 0.8, "float"),
    "n_atr": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
    "k_stop": (0.5, 3.0, "float"),
}


def indicators(df, k_desp, frac_absorcion, n_atr, hold_max, k_stop):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # Rango verdadero (true range) de cada barra, sin usar información futura.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media del rango verdadero de las n_atr barras PREVIAS (excluye la barra
    # actual): es la escala de "movimiento normal" contra la que se mide si
    # el desplazamiento de la barra de apertura es anómalo.
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_prev = atr.shift(1)

    # Movimiento de la barra (en precio, misma unidad que atr_prev).
    ret = close - open_

    # Rango propio de la barra y posición del cierre dentro de ese rango.
    rng = high - low
    rng_safe = rng.where(rng > 0)
    frac_desde_minimo = (close - low) / rng_safe

    # Ancla de tendencia: media móvil simple de n_atr barras (incluye la
    # barra actual, que ya se conoce en el momento de decidir sobre su
    # propio cierre).
    ancla = close.rolling(window=n_atr, min_periods=n_atr).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    es_apertura = hour == HORA_APERTURA

    cond_desplazamiento = (ret < 0) & (ret.abs() > k_desp * atr_prev)
    cond_absorcion = frac_desde_minimo > frac_absorcion
    cond_tendencia = close > ancla

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "atr_prev": atr_prev,
            "ret": ret,
            "rng": rng,
            "frac_desde_minimo": frac_desde_minimo,
            "ancla": ancla,
            "hour": hour.astype(float),
            "es_apertura": es_apertura.astype(float),
            "cond_desplazamiento": cond_desplazamiento.astype(float),
            "cond_absorcion": cond_absorcion.astype(float),
            "cond_tendencia": cond_tendencia.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_desp, frac_absorcion, n_atr, hold_max, k_stop):
    ind = indicators(df, k_desp, frac_absorcion, n_atr, hold_max, k_stop)

    patron_valido = (
        (ind["es_apertura"] > 0.5)
        & (ind["cond_desplazamiento"] > 0.5)
        & (ind["cond_absorcion"] > 0.5)
        & (ind["cond_tendencia"] > 0.5)
    ).fillna(False)

    low = df["low"]
    atr_prev = ind["atr_prev"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_desde_entrada = 0
    nivel_stop = -np.inf

    patron_arr = patron_valido.to_numpy()
    low_arr = low.to_numpy()
    atr_prev_arr = atr_prev.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            toco_stop = low_arr[i] < nivel_stop
            venci_horizonte = barras_desde_entrada >= hold_max
            if toco_stop or venci_horizonte:
                exits.iat[i] = True
                en_posicion = False

        if not en_posicion and patron_arr[i]:
            entries.iat[i] = True
            en_posicion = True
            barras_desde_entrada = 0
            nivel_stop = low_arr[i] - k_stop * atr_prev_arr[i]

    return entries, exits