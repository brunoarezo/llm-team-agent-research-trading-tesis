import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d": (10.0, 80.0, "float"),
    "h": (2, 6, "int"),
    "g": (20.0, 150.0, "float"),
}


def indicators(df, d, h, g):
    close = df["close"]
    high = df["high"]
    idx = df.index

    # Identificador de sesion (dia calendario del propio bar, nunca mira al futuro)
    session_date = pd.Series(idx.date, index=idx)

    # Posicion dentro de la sesion: cumcount es una cuenta ACUMULADA, solo usa
    # filas pasadas y la actual dentro del mismo grupo, nunca filas futuras.
    bar_num = session_date.groupby(session_date).cumcount() + 1

    # Maximo de las dos primeras barras de la sesion, visto desde la tercera:
    # son siempre las dos filas inmediatamente anteriores (shift positivo = pasado).
    prev_high1 = high.shift(1)
    prev_high2 = high.shift(2)
    ref_high_2bars = pd.concat([prev_high1, prev_high2], axis=1).max(axis=1)

    breakout_bps = (close - ref_high_2bars) / ref_high_2bars * 10000.0

    out = pd.DataFrame(
        {
            "bar_num": bar_num.astype(float),
            "ref_high_2bars": ref_high_2bars,
            "breakout_bps": breakout_bps,
            "d_umbral_bps": pd.Series(float(d), index=idx),
            "h_barras_objetivo": pd.Series(float(h), index=idx),
            "g_objetivo_bps": pd.Series(float(g), index=idx),
        },
        index=idx,
    )
    return out


def generate_signals(df, d, h, g):
    ind = indicators(df, d, h, g)
    bar_num = ind["bar_num"].to_numpy()
    breakout_bps = ind["breakout_bps"].to_numpy()
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_held = 0
    prev_bn = None

    for i in range(n):
        bn = bar_num[i]

        if in_position:
            # Si la cuenta de barra de la sesion no sigue subiendo respecto a la
            # barra anterior, ya empezo una sesion nueva (dato PRESENTE de la
            # fila i comparado con el PASADO de la fila i-1; nada de la fila i+1
            # se usa). Esto cierra posiciones abiertas en sesiones cortas antes
            # de que puedan quedar tenencias nocturnas.
            new_session_started = (prev_bn is not None) and (bn <= prev_bn)
            if new_session_started:
                exits[i] = True
                in_position = False
                bars_held = 0
            else:
                bars_held += 1
                target_price = entry_price * (1.0 + g / 10000.0)
                if high[i] >= target_price:
                    exits[i] = True
                    in_position = False
                    bars_held = 0
                elif bars_held >= h or bn >= 7:
                    exits[i] = True
                    in_position = False
                    bars_held = 0
        else:
            if bn == 3 and not np.isnan(breakout_bps[i]) and breakout_bps[i] >= d:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                bars_held = 0

        prev_bn = bn

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s