import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (3, 15, "int"),
    "q": (30, 150, "int"),
    "u": (1.3, 3.0, "float"),
    "max_hold": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, p, q, u, max_hold):
    tr = _true_range(df)

    vol_rap = tr.rolling(window=p, min_periods=p).mean()
    vol_lenta = tr.rolling(window=q, min_periods=q).median()

    pico = vol_rap > (u * vol_lenta)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["vol_rap"] = vol_rap
    out["vol_lenta"] = vol_lenta
    out["umbral_pico"] = u * vol_lenta
    out["pico"] = pico.astype(float)

    return out


def generate_signals(df, p, q, u, max_hold):
    ind = indicators(df, p, q, u, max_hold)

    vol_rap = ind["vol_rap"]
    vol_lenta = ind["vol_lenta"]
    pico = ind["pico"] > 0.5
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = vol_rap.notna() & vol_lenta.notna()

    # Estado: si hubo un pico reciente aun no "resuelto" (no ha entrado ni
    # ha vuelto a comprimirse todavia), guardamos el precio de cierre del
    # pico mas reciente para comparar la compresion posterior.
    en_pico_pendiente = False
    close_del_pico = np.nan

    posicion_abierta = False
    barras_en_posicion = 0

    idx = df.index

    for i in range(n):
        if not valid.iloc[i]:
            continue

        vr = vol_rap.iloc[i]
        vl = vol_lenta.iloc[i]
        umbral_pico_i = u * vl
        c = close.iloc[i]

        if posicion_abierta:
            barras_en_posicion += 1
            # Salida: normalizacion completa (vol_rap < vol_lenta, sin
            # multiplicador) o tiempo maximo alcanzado.
            if vr < vl or barras_en_posicion >= max_hold:
                exits.iloc[i] = True
                posicion_abierta = False
                barras_en_posicion = 0
            continue

        if pico.iloc[i]:
            # Nueva barra de pico (o continuacion del pico): actualizamos
            # el cierre de referencia del pico mas reciente.
            en_pico_pendiente = True
            close_del_pico = c
            continue

        if en_pico_pendiente:
            # Ya no estamos en pico (vol_rap volvio a caer por debajo de
            # u * vol_lenta): la volatilidad se esta comprimiendo tras el
            # pico previo.
            if vr < umbral_pico_i and c < close_del_pico:
                entries.iloc[i] = True
                posicion_abierta = True
                barras_en_posicion = 0
                en_pico_pendiente = False
            elif vr < umbral_pico_i:
                # Se comprimio pero el precio no quedo deprimido respecto
                # al pico: descartamos la senal de este episodio de pico.
                en_pico_pendiente = False

    return entries, exits