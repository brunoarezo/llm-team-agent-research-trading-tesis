import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Libra-yen 2h: relevo sin contraparte Tokio-Londres, comprado en la apertura
# europea. Solo opera largo. Entrada se decide y se estampa al cierre de la
# barra de broker de las 08:00 (cierre contado Tokio -> apertura Londres).
# Salida por objetivo, stop o cierre forzado a las 16:00 de broker del mismo
# dia (o la siguiente barra operable si esa barra falta por festivo).
# ---------------------------------------------------------------------------

MOV_BARRA = 0.001169  # movimiento medio por barra (0.1169%), unidad de objetivo/stop
SIGMA_BARRA = MOV_BARRA / 0.8  # sigma de barra usada para el umbral de entrada

PARAM_SPACE = {
    "umbral_sigma": (0.3, 1.5, "float"),
    "objetivo_mov": (0.8, 3.0, "float"),
    "stop_mov": (0.4, 2.2, "float"),
}


def indicators(df, umbral_sigma, objetivo_mov, stop_mov):
    hour = df.index.hour

    barra_return = df["close"] / df["open"] - 1.0
    es_barra_decision = pd.Series(hour == 8, index=df.index)
    es_barra_cierre_forzado = pd.Series(hour == 16, index=df.index)
    umbral_entrada = -umbral_sigma * SIGMA_BARRA

    out = pd.DataFrame(index=df.index)
    out["barra_return"] = barra_return
    out["hour"] = hour
    out["es_barra_decision"] = es_barra_decision.astype(float)
    out["es_barra_cierre_forzado"] = es_barra_cierre_forzado.astype(float)
    out["umbral_entrada"] = umbral_entrada
    out["disparo_entrada"] = (barra_return <= umbral_entrada) & es_barra_decision
    out["objetivo_frac"] = objetivo_mov * MOV_BARRA
    out["stop_frac"] = stop_mov * MOV_BARRA
    return out


def generate_signals(df, umbral_sigma, objetivo_mov, stop_mov):
    close = df["close"]
    open_ = df["open"]
    idx = df.index
    n = len(df)

    hour = idx.hour
    barra_return = (close / open_ - 1.0).to_numpy()
    umbral_entrada = -umbral_sigma * SIGMA_BARRA
    objetivo_frac = objetivo_mov * MOV_BARRA
    stop_frac = stop_mov * MOV_BARRA

    close_vals = close.to_numpy()
    try:
        dates = idx.date
    except AttributeError:
        dates = np.array([None] * n)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = None
    entry_date = None
    target_price = None
    stop_price = None

    for i in range(n):
        h = hour[i]

        if in_position:
            c = close_vals[i]
            exit_now = False

            if c >= target_price:
                exit_now = True
            elif c <= stop_price:
                exit_now = True
            elif dates[i] == entry_date and h == 16:
                exit_now = True
            elif dates[i] is not None and entry_date is not None and dates[i] > entry_date:
                # la barra de cierre forzado (16:00) no existio (festivo):
                # se liquida en la primera barra operable disponible.
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = None
                entry_date = None
                target_price = None
                stop_price = None
        else:
            # la barra de las 00:00 nunca es barra de decision; solo decide
            # la barra cuya hora de broker es 08:00
            if h == 8 and barra_return[i] <= umbral_entrada:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_date = dates[i]
                target_price = entry_price * (1.0 + objetivo_frac)
                stop_price = entry_price * (1.0 - stop_frac)

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits