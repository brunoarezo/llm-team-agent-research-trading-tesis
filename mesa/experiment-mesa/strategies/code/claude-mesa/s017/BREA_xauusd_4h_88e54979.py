import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Oro 4h: la ruptura que solo vale si el techo roto es la estanteria
# donde se cruzo el papel
# --------------------------------------------------------------------------
# Entrada (solo largo): ruptura desnuda del maximo de los HIGH de las
# w_shelf barras previas (excluida la barra actual) Y, ademas, la barra
# que marco ese maximo esta entre las n_shelf barras de mayor VOLUMEN de
# esa misma ventana (la estanteria donde se cruzo papel, no un maximo de
# paso). Con n_shelf == w_shelf la condicion de volumen se cumple siempre
# (quiebre desnudo, extremo laxo); con n_shelf = 1 solo vale si el techo
# lo marco la barra de mayor volumen de la ventana (extremo estricto).
#
# Salida: cierre por debajo del nivel roto vigente en la entrada
# (invalidacion), o vencimiento de un presupuesto de ciclo CONSTANTE de
# 16 barras de 4h (no optimizable). Si la invalidacion o el vencimiento
# caen en la barra de las 00:00 del broker, la liquidacion se posterga al
# cierre de la siguiente barra operable. No se entra ni se sale en la
# barra de las 00:00.
# --------------------------------------------------------------------------

MAX_HOLD_BARS = 16  # presupuesto de ciclo, constante y no optimizable

PARAM_SPACE = {
    "w_shelf": (10, 160, "int"),
    "n_shelf": (1, 8, "int"),
}


def indicators(df, w_shelf, n_shelf):
    """
    Devuelve los valores continuos intermedios:
      - shelf_high: maximo de los high de las w_shelf barras previas
        (excluida la barra actual). Es el techo que la ruptura desnuda
        debe superar.
      - shelf_vol_rank: rango de volumen (1 = mayor volumen) de la barra
        que marco ese maximo, dentro de la misma ventana de w_shelf
        barras. Es el estadistico de orden que localiza si ese techo es
        una estanteria donde se cruzo papel.
    Ambos se calculan solo con informacion estrictamente anterior a la
    barra actual (ventana shift(1)-like, nunca incluye la barra i).
    """
    w_shelf = int(round(w_shelf))
    n_shelf = int(round(n_shelf))  # declarado por contrato; no se usa aqui

    high = df["high"].to_numpy(dtype=float)
    volume = df["volume"].to_numpy(dtype=float)
    n = len(df)

    shelf_high = np.full(n, np.nan)
    shelf_vol_rank = np.full(n, np.nan)

    for i in range(n):
        if i < w_shelf:
            continue
        win_high = high[i - w_shelf:i]
        win_vol = volume[i - w_shelf:i]

        max_idx = int(np.argmax(win_high))
        shelf_high[i] = win_high[max_idx]

        vol_at_max = win_vol[max_idx]
        # rango 1 = mayor volumen de la ventana
        shelf_vol_rank[i] = np.sum(win_vol > vol_at_max) + 1

    return pd.DataFrame(
        {
            "shelf_high": shelf_high,
            "shelf_vol_rank": shelf_vol_rank,
        },
        index=df.index,
    )


def generate_signals(df, w_shelf, n_shelf):
    """
    Entradas: solo largo, en barras operables (hora del broker != 00:00),
    sin posicion abierta, cuando el cierre rompe shelf_high Y la barra
    que marco ese techo esta entre las n_shelf de mayor volumen de la
    ventana.

    Salidas: invalidacion (cierre por debajo del nivel roto vigente en la
    entrada) o vencimiento del presupuesto de ciclo (MAX_HOLD_BARS barras
    desde la entrada). Si el gatillo de salida cae en una barra no
    operable (00:00), se posterga la liquidacion hasta el cierre de la
    siguiente barra operable.
    """
    w_shelf = int(round(w_shelf))
    n_shelf = int(round(n_shelf))
    n_eff = min(n_shelf, w_shelf)

    ind = indicators(df, w_shelf, n_shelf)
    shelf_high = ind["shelf_high"].to_numpy()
    shelf_vol_rank = ind["shelf_vol_rank"].to_numpy()

    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    # barra operable: hora del broker distinta de 00:00
    try:
        hours = df.index.hour
        operable = (hours != 0).to_numpy() if hasattr(hours, "to_numpy") else np.asarray(hours) != 0
    except AttributeError:
        operable = np.ones(n, dtype=bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    entry_level = np.nan
    bars_in_pos = 0

    for i in range(n):
        op = bool(operable[i])

        if in_position:
            bars_in_pos += 1

            if not pending_exit:
                invalidated = close[i] < entry_level
                expired = bars_in_pos >= MAX_HOLD_BARS
                if invalidated or expired:
                    if op:
                        exits[i] = True
                        in_position = False
                        entry_level = np.nan
                        bars_in_pos = 0
                    else:
                        pending_exit = True
            else:
                if op:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    entry_level = np.nan
                    bars_in_pos = 0
        else:
            if op and not np.isnan(shelf_high[i]):
                breakout = close[i] > shelf_high[i]
                shelf_ok = shelf_vol_rank[i] <= n_eff
                if breakout and shelf_ok:
                    entries[i] = True
                    in_position = True
                    entry_level = shelf_high[i]
                    bars_in_pos = 0

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )