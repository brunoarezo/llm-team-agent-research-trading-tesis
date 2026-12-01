import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_grupo": (0, 2, "int"),
    "hora_inicio": (7, 10, "int"),
    "hold_bars": (2, 6, "int"),
    "max_subida_previa": (0.01, 0.025, "float"),
}


def _dia_valido(dow, dias_grupo):
    # dias_grupo codifica el grupo de días hábiles a incluir:
    # 0 -> lunes
    # 1 -> lunes-martes
    # 2 -> lunes-martes-miércoles
    if dias_grupo == 0:
        permitido = {0}
    elif dias_grupo == 1:
        permitido = {0, 1}
    else:
        permitido = {0, 1, 2}
    return dow.isin(permitido)


def indicators(df, dias_grupo, hora_inicio, hold_bars, max_subida_previa):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Retorno de la sesión previa cerrada (close a close, usando datos ya materializados).
    ret_sesion_previa = df["close"].pct_change()

    dia_valido = _dia_valido(dow, dias_grupo).astype(float)
    hora_valida = (hour == hora_inicio).astype(float)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["ret_sesion_previa"] = ret_sesion_previa
    out["dia_valido"] = dia_valido
    out["hora_valida"] = hora_valida
    out["condicion_subida_previa"] = (ret_sesion_previa <= max_subida_previa).astype(float)

    return out


def generate_signals(df, dias_grupo, hora_inicio, hold_bars, max_subida_previa):
    ind = indicators(df, dias_grupo, hora_inicio, hold_bars, max_subida_previa)

    dia_valido = ind["dia_valido"] > 0.5
    hora_valida = ind["hora_valida"] > 0.5

    # La condición de subida previa usa el retorno de la sesión anterior ya cerrada
    # (pct_change sin shift negativo: compara close actual vs close anterior, ambos
    # ya conocidos en la barra actual).
    ret_previo_valido = ind["ret_sesion_previa"] <= max_subida_previa
    ret_previo_valido = ret_previo_valido.fillna(False)

    entries = dia_valido & hora_valida & ret_previo_valido

    n = len(df)
    exit_idx = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_idx[target] = True

    exits = pd.Series(exit_idx, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits