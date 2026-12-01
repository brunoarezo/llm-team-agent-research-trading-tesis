import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (60, 400, "int"),
    "n_mom": (10, 120, "int"),
    "n_confirm": (2, 15, "int"),
}


def indicators(df_a, df_b, n_lento, n_mom, n_confirm):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    media_lenta = s.rolling(window=n_lento, min_periods=n_lento).mean()
    s_mom_ref = s.shift(n_mom)

    momentum = s - s_mom_ref
    desvio_media = s - media_lenta

    raw_signo = pd.Series(0, index=s.index)
    raw_signo[(desvio_media > 0) & (momentum > 0)] = 1
    raw_signo[(desvio_media < 0) & (momentum < 0)] = -1

    persistencia = raw_signo.rolling(window=n_confirm, min_periods=n_confirm).apply(
        lambda x: 1 if (x == 1).all() else (-1 if (x == -1).all() else 0),
        raw=True,
    )

    inverso_signo = pd.Series(0, index=s.index)
    inverso_signo[momentum > 0] = 1
    inverso_signo[momentum < 0] = -1
    inverso_persistencia = inverso_signo.rolling(window=n_confirm, min_periods=n_confirm).apply(
        lambda x: 1 if (x == 1).all() else (-1 if (x == -1).all() else 0),
        raw=True,
    )

    df = pd.DataFrame(index=s.index)
    df["s"] = s
    df["media_lenta"] = media_lenta
    df["momentum"] = momentum
    df["desvio_media"] = desvio_media
    df["signo_crudo"] = raw_signo
    df["persistencia"] = persistencia
    df["inversa_persistencia"] = inverso_persistencia
    return df


def generate_signals(df_a, df_b, n_lento, n_mom, n_confirm):
    ind = indicators(df_a, df_b, n_lento, n_mom, n_confirm)

    persistencia = ind["persistencia"]
    persistencia_prev = persistencia.shift(1)

    s = ind["s"]
    media_lenta = ind["media_lenta"]
    momentum = ind["momentum"]

    cruce_bajista_media = (s < media_lenta) & (s.shift(1) >= media_lenta.shift(1))
    cruce_alcista_media = (s > media_lenta) & (s.shift(1) <= media_lenta.shift(1))

    inversa_persistencia = ind["inversa_persistencia"]

    entradas_largo = (persistencia == 1) & (persistencia_prev != 1)
    entradas_corto = (persistencia == -1) & (persistencia_prev != -1)

    salidas_largo = cruce_bajista_media | (inversa_persistencia == -1)
    salidas_corto = cruce_alcista_media | (inversa_persistencia == 1)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto