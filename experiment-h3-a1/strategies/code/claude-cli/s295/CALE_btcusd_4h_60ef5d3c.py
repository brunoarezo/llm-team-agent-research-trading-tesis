import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (2, 12, "int"),
    "umbral_caida": (0.02, 0.20, "float"),
}


def indicators(df, n_ret, umbral_caida):
    dow = df.index.dayofweek
    ret_n = df["close"].pct_change(n_ret)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["ret_n"] = ret_n
    out["is_saturday"] = (dow == 5).astype(int)
    out["is_sunday"] = (dow == 6).astype(int)
    out["umbral_caida"] = umbral_caida
    return out


def generate_signals(df, n_ret, umbral_caida):
    dow = df.index.to_series().dt.dayofweek

    is_saturday = dow == 5
    is_sunday = dow == 6

    # primera barra de sábado: sábado actual y barra previa no era sábado
    prev_dow = dow.shift(1)
    first_saturday_bar = is_saturday & (prev_dow != 5)

    # última barra de domingo: domingo actual y siguiente barra no es domingo
    # (sin usar shift negativo: se detecta al llegar a la última barra de domingo
    # comparando con la barra anterior no sirve; usamos el cambio de día hacia
    # el lunes evaluado sobre la barra ACTUAL de domingo, esperando a que la
    # próxima barra observada dentro del propio bucle vectorizado sea lunes,
    # lo cual solo puede confirmarse retrospectivamente en la barra de lunes).
    # Para no mirar al futuro, la salida se ejecuta en la PRIMERA barra que
    # deja de ser domingo (lunes), cerrando así al cierre de esa barra de
    # transición, que es información ya disponible en ese instante.
    next_is_not_sunday_confirmed_on_monday = (dow == 0) & (prev_dow == 6)

    ret_n = df["close"].pct_change(n_ret)
    no_cascada = ret_n >= -umbral_caida

    entries = first_saturday_bar & no_cascada
    exits = next_is_not_sunday_confirmed_on_monday

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits