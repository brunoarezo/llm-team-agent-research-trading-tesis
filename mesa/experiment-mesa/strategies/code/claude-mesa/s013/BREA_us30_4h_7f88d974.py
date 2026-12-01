import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Dow 4h: techo rodante (entrada en ruptura) / suelo rodante (salida)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "w_in": (10, 70, "int"),      # ventana del maximo rodante de entrada (barras)
    "w_out": (5, 40, "int"),      # ventana del minimo rodante de salida (barras)
    "hold_max": (15, 100, "int"), # tope de tenencia en barras desde la entrada
}


def indicators(df, w_in, w_out, hold_max):
    """
    Valores continuos intermedios:
      H_t = maximo rodante de high sobre las w_in barras CERRADAS anteriores a t
      L_t = minimo rodante de low  sobre las w_out barras CERRADAS anteriores a t
    hold_max no genera un indicador continuo propio (es un contador de barras),
    pero se devuelve para dejar trazabilidad del parametro.
    """
    high = df["high"]
    low = df["low"]

    # shift(1) asegura que solo se usan barras ya cerradas antes de t.
    H = high.shift(1).rolling(window=w_in, min_periods=w_in).max()
    L = low.shift(1).rolling(window=w_out, min_periods=w_out).min()

    out = pd.DataFrame(index=df.index)
    out["H_roll_in"] = H
    out["L_roll_out"] = L
    out["hold_max_barras"] = float(hold_max)
    return out


def generate_signals(df, w_in, w_out, hold_max):
    ind = indicators(df, w_in, w_out, hold_max)
    H = ind["H_roll_in"].to_numpy()
    L = ind["L_roll_out"].to_numpy()
    close = df["close"].to_numpy()

    # Hora del broker: la barra de las 00:00 no es operable (ni para entrar ni
    # para salir); el evento se difiere a la siguiente barra evaluable.
    hour = df.index.hour.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1

    for t in range(n):
        if hour[t] == 0:
            # Barra no operable: ni se entra ni se sale aqui. La condicion se
            # reevalua de forma natural en la barra siguiente (04:00) con el
            # H / L vigentes en ese momento -> diferimiento implicito.
            continue

        if not in_position:
            h_t = H[t]
            if not np.isnan(h_t) and close[t] > h_t:
                entries[t] = True
                in_position = True
                entry_bar = t
        else:
            bars_held = t - entry_bar
            l_t = L[t]
            floor_break = (not np.isnan(l_t)) and (close[t] < l_t)
            time_stop = bars_held >= hold_max
            if floor_break or time_stop:
                exits[t] = True
                in_position = False
                entry_bar = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s