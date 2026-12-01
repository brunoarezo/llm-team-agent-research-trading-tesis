import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 16, "int"),
    "umbral_ret": (-0.03, 0.03, "float"),
    "hold_bars": (1, 8, "int"),
    "cierre_hora": (14, 19, "int"),
}

# Días centrales de la semana (martes=1, miércoles=2, jueves=3) — regla fija,
# no es un parámetro libre: forma parte de la tesis (evitar apertura/cierre
# de semana), no de algo que deba optimizarse.
_DIAS_CENTRALES = (1, 2, 3)


def indicators(df, hora_entrada, umbral_ret, hold_bars, cierre_hora):
    idx = df.index
    dia = idx.normalize()

    # Apertura de la primera barra europea de cada día (ya conocida desde
    # el inicio de la sesión, no usa información futura dentro del día).
    apertura_dia = df.groupby(dia)["open"].transform("first")

    # Cierre de la barra anterior (ya cerrada) y retorno acumulado de la
    # sesión europea hasta ese momento.
    cierre_prev = df["close"].shift(1)
    ret_sesion = cierre_prev / apertura_dia - 1.0

    hora = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)

    out = pd.DataFrame(
        {
            "apertura_dia": apertura_dia,
            "cierre_prev": cierre_prev,
            "ret_sesion": ret_sesion,
            "hora": hora,
            "dow": dow,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, cierre_hora):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, cierre_hora)

    es_hora_entrada = ind["hora"] == hora_entrada
    es_dia_central = ind["dow"].isin(_DIAS_CENTRALES)
    ret_bajo_umbral = ind["ret_sesion"] < umbral_ret

    entries = (es_hora_entrada & es_dia_central & ret_bajo_umbral).fillna(False)
    entries = entries.to_numpy()

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    horas = ind["hora"].to_numpy()
    dias = df.index.normalize().to_numpy()

    pos_entradas = np.where(entries)[0]
    for i in pos_entradas:
        dia_i = dias[i]
        exit_pos = min(i + hold_bars, n - 1)

        j = i + 1
        while j < n and dias[j] == dia_i:
            if horas[j] >= cierre_hora:
                exit_pos = min(exit_pos, j)
                break
            j += 1

        exits[exit_pos] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits