import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "hora_salida": (7, 12, "int"),
    "umbral_cesion": (0.2, 2.0, "float"),
    "n_atr": (5, 30, "int"),
    "max_barras": (4, 16, "int"),
}


def _sesion_return(df, hora_entrada):
    """
    Retorno acumulado del "bloque de sesión previa" (Londres/NY), definido
    como el tramo de horas que va desde la hora_salida (apertura de Londres
    del día anterior) hasta la hora_entrada del tramo asiático actual,
    usando únicamente barras ya cerradas.
    """
    idx = df.index
    horas = idx.hour

    # Marca de inicio de cada "día operativo" asiático: la barra de hora_entrada
    es_inicio_bloque = horas == hora_entrada

    open_ = df["open"].values
    close_ = df["close"].values
    n = len(df)

    ret_sesion = np.full(n, np.nan)

    # Buscar, para cada barra de inicio de bloque, el retorno acumulado
    # desde la barra siguiente al bloque anterior de hora_entrada hasta
    # el cierre de la barra inmediatamente anterior (última barra cerrada
    # antes de la entrada).
    inicio_idx = np.where(es_inicio_bloque)[0]

    for k in range(1, len(inicio_idx)):
        i_prev = inicio_idx[k - 1]
        i_curr = inicio_idx[k]
        if i_curr - 1 < i_prev:
            continue
        # retorno desde el open del bloque previo hasta el close de la
        # última barra cerrada antes del bloque actual
        o = open_[i_prev]
        c = close_[i_curr - 1]
        if o != 0 and not np.isnan(o) and not np.isnan(c):
            ret_sesion[i_curr] = (c - o) / o

    return pd.Series(ret_sesion, index=idx)


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, hora_entrada, hora_salida, umbral_cesion, n_atr, max_barras):
    ret_sesion = _sesion_return(df, hora_entrada)
    atr = _atr(df, n_atr)
    atr_shift = atr.shift(1)  # ATR calculado con barras hasta la barra previa
    close_shift = df["close"].shift(1)
    atr_pct = atr_shift / close_shift.replace(0, np.nan)

    umbral_ret = -umbral_cesion * atr_pct

    out = pd.DataFrame(index=df.index)
    out["ret_sesion_previa"] = ret_sesion
    out["atr_pct"] = atr_pct
    out["umbral_ret"] = umbral_ret
    out["cesion_detectada"] = (ret_sesion < umbral_ret).astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_cesion, n_atr, max_barras):
    ind = indicators(df, hora_entrada, hora_salida, umbral_cesion, n_atr, max_barras)

    horas = df.index.hour
    es_hora_entrada = horas == hora_entrada
    es_hora_salida = horas == hora_salida

    cesion = ind["cesion_detectada"].fillna(0).astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries = es_hora_entrada & cesion

    # Salida: en la hora_salida del mismo día, o tras max_barras barras
    entries_idx = np.where(entries.values)[0]
    n = len(df)
    exit_mask = np.zeros(n, dtype=bool)

    for i in entries_idx:
        limite = min(i + max_barras, n - 1)
        salida_fijada = False
        for j in range(i + 1, limite + 1):
            if es_hora_salida[j]:
                exit_mask[j] = True
                salida_fijada = True
                break
        if not salida_fijada:
            exit_mask[limite] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits