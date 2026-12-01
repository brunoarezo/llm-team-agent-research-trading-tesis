import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Oro 4h: la edad del techo contra la edad del suelo, con compuerta por
# percentil propio
#
# A_t = (edad_suelo_t - edad_techo_t) / n
#   edad_techo_t = barras transcurridas desde que se marco el maximo de high
#                  dentro de las ultimas n barras cerradas (incluye t)
#   edad_suelo_t = lo mismo con el minimo de low
#
# Entrada en largo cuando A_t cae en la fraccion p superior de la
# distribucion de A sobre las 500 barras cerradas ANTERIORES a t, y no hay
# posicion abierta. Salida unica por tiempo a 'hold' barras de la entrada.
# Regla de medianoche aplicada tanto en entrada como en salida.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n": (10, 80, "int"),
    "p": (0.15, 0.75, "float"),
    "hold": (20, 85, "int"),
}

_WIN_PCTL = 500  # ventana fija (constante literal) para la compuerta por percentil


def _age_of_max(arr):
    # posicion del maximo dentro de la ventana, medida desde el final (0 = barra actual)
    idx = np.argmax(arr)
    return (len(arr) - 1) - idx


def _age_of_min(arr):
    idx = np.argmin(arr)
    return (len(arr) - 1) - idx


def indicators(df, n, p, hold):
    high = df["high"]
    low = df["low"]

    edad_techo = high.rolling(window=n, min_periods=n).apply(_age_of_max, raw=True)
    edad_suelo = low.rolling(window=n, min_periods=n).apply(_age_of_min, raw=True)

    A = (edad_suelo - edad_techo) / float(n)

    # Umbral: percentil (1-p) de A sobre las 500 barras cerradas ANTERIORES a t.
    # shift(1) excluye la barra t de su propia ventana de referencia.
    threshold = A.rolling(window=_WIN_PCTL, min_periods=_WIN_PCTL).quantile(1.0 - p).shift(1)

    out = pd.DataFrame(
        {
            "edad_techo": edad_techo,
            "edad_suelo": edad_suelo,
            "A": A,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, p, hold):
    ind = indicators(df, n, p, hold)
    A = ind["A"]
    threshold = ind["threshold"]

    # Condicion cruda: A en la fraccion p superior de su propia distribucion reciente.
    cond = (A >= threshold) & A.notna() & threshold.notna()

    hours = df.index.hour
    # Regla de medianoche en la entrada: la barra de 00:00 no es operable.
    # (si la condicion seguia viva en la barra de 00:00, al suprimirla la propia
    # barra de 04:00 siguiente la reevalua con su propio dato -> coincide con
    # "se ejecuta en la 04:00 si alli se cumple, se descarta si no")
    cond_tradeable = cond & pd.Series(hours != 0, index=df.index)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_vals = cond_tradeable.to_numpy()
    hour_vals = hours.to_numpy()

    in_position = False
    exit_pos = -1
    i = 0
    while i < n_bars:
        if not in_position:
            if cond_vals[i]:
                entries.iloc[i] = True
                exit_i = i + hold
                if exit_i >= n_bars:
                    exit_i = n_bars - 1
                # Regla de medianoche en la salida: posponer al cierre de la
                # siguiente barra de 04:00 (la barra inmediatamente posterior
                # en una serie regular de 4h).
                if hour_vals[exit_i] == 0 and exit_i + 1 < n_bars:
                    exit_i += 1
                exits.iloc[exit_i] = True
                in_position = True
                exit_pos = exit_i
        else:
            if i == exit_pos:
                in_position = False
        i += 1

    return entries, exits