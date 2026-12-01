import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lb_in": (8, 40, "int"),      # lookback del canal de ruptura para la entrada (en barras de 2h)
    "mom_lb": (5, 30, "int"),     # lookback del momentum acumulado que filtra la entrada
    "lb_out": (5, 30, "int"),     # lookback del canal de ruptura a la baja para la salida
    "max_hold": (10, 80, "int"),  # máximo de barras en posición antes de forzar la salida
}


def indicators(df, lb_in, mom_lb, lb_out, max_hold):
    """
    Devuelve los valores continuos usados para construir las señales:
      - roll_max_in: máximo móvil de `close` sobre las últimas lb_in barras (incluye la barra actual,
        no usa información futura porque solo mira hacia atrás).
      - mom: retorno acumulado de las últimas mom_lb barras (close actual vs close de hace mom_lb barras).
      - roll_min_out: mínimo móvil de `close` sobre las lb_out barras ANTERIORES a la actual
        (se excluye la barra actual con shift(1) para que la condición de ruptura a la baja
        pueda dispararse en la propia barra).
    """
    close = df["close"]

    roll_max_in = close.rolling(lb_in).max()
    mom = close.pct_change(mom_lb)
    roll_min_out = close.shift(1).rolling(lb_out).min()

    out = pd.DataFrame(index=df.index)
    out["roll_max_in"] = roll_max_in
    out["mom"] = mom
    out["roll_min_out"] = roll_min_out
    # max_hold no genera un indicador continuo propio: gobierna la salida temporal
    # (recuento de barras en posición) dentro de generate_signals.
    return out


def generate_signals(df, lb_in, mom_lb, lb_out, max_hold):
    """
    Entrada larga: el cierre de la barra cerrada es el máximo de las últimas lb_in barras
    Y el retorno acumulado de las últimas mom_lb barras es positivo.

    Salida: el cierre cae por debajo del mínimo de las últimas lb_out barras (excluyendo
    la barra actual), o han transcurrido max_hold barras desde la entrada.

    Se recorre la serie en orden temporal para llevar el estado de la posición, de modo que
    la salida por `max_hold` y la salida por ruptura de `lb_out` queden correctamente
    referenciadas a la barra de entrada real (sin usar información futura en ningún punto).
    """
    close = df["close"]
    ind = indicators(df, lb_in, mom_lb, lb_out, max_hold)

    entry_cond = (close >= ind["roll_max_in"]) & (ind["mom"] > 0)
    exit_cond = close < ind["roll_min_out"]

    entry_cond = entry_cond.fillna(False).to_numpy()
    exit_cond = exit_cond.fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_cond[i] or bars_in_pos >= max_hold:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits