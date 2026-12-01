import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (2, 10, "int"),
    "j": (2, 10, "int"),
}


def _session_keys(df):
    # Clave de sesion de broker = dia natural del indice (no se usa nada futuro,
    # es solo una etiqueta de agrupacion derivada de la propia marca temporal de la barra).
    return df.index.normalize()


def indicators(df, n, j):
    idx = df.index
    session_key = _session_keys(df)

    # Maximo de high DENTRO de cada sesion (agregado por dia). Esto en si mismo
    # no mira al futuro de otras sesiones; es solo un resumen de las barras que
    # pertenecen a ese mismo dia.
    sess_high = df["high"].groupby(session_key).max()
    sess_high = sess_high.sort_index()

    # Nivel SH para la sesion s = maximo de high de las n sesiones COMPLETAS
    # inmediatamente anteriores a s. El rolling(n) que termina en la sesion s-1
    # y luego se desplaza con shift(1) para que, al mapearlo a la sesion s,
    # jamas incluya el propio high de la sesion s (ni de ninguna posterior).
    sess_SH = sess_high.rolling(window=n, min_periods=n).max().shift(1)

    # Se mapea el valor de sesion a cada barra de esa sesion (se repite n veces
    # por sesion => "se recalcula una sola vez por sesion y permanece constante").
    SH = session_key.map(sess_SH)
    SH = pd.Series(SH.values, index=idx, name="SH")

    # Suelo de salida FL: minimo de los low de las j barras previas YA CERRADAS
    # (shift(1) antes del rolling garantiza que la barra t nunca se mira a si misma).
    FL = df["low"].shift(1).rolling(window=j, min_periods=j).min()
    FL.name = "FL"

    out = pd.DataFrame(index=idx)
    out["SH"] = SH
    out["FL"] = FL
    return out


def generate_signals(df, n, j):
    ind = indicators(df, n, j)
    SH = ind["SH"]
    FL = ind["FL"]

    close = df["close"].values
    SH_vals = SH.values
    FL_vals = FL.values
    n_bars = len(df)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    max_hold = 5 * n  # exactamente n sesiones de broker (5 barras/sesion)

    in_position = False
    entry_idx = -1

    for t in range(n_bars):
        if not in_position:
            if not np.isnan(SH_vals[t]) and close[t] > SH_vals[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
        else:
            bars_held = t - entry_idx
            floor_breach = (not np.isnan(FL_vals[t])) and (close[t] < FL_vals[t])
            time_stop = bars_held >= max_hold
            if floor_breach or time_stop:
                exits[t] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index, name="entries")
    exits = pd.Series(exits, index=df.index, name="exits")
    return entries, exits