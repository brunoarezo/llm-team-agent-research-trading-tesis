import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_mult": (0.2, 2.0, "float"),
    "hold_bars": (1, 6, "int"),
    "hora_apertura": (7, 10, "int"),
    "hora_cierre": (14, 17, "int"),
}


def _sesion_info(df, hora_apertura, hora_cierre):
    idx = df.index
    horas = idx.hour
    dias = idx.normalize()

    es_apertura = horas == hora_apertura
    es_cierre_sesion = horas == hora_cierre

    return dias, es_apertura, es_cierre_sesion


def indicators(df, atr_n, gap_mult, hold_bars, hora_apertura, hora_cierre):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    dias, es_apertura, es_cierre_sesion = _sesion_info(df, hora_apertura, hora_cierre)

    # Para cada barra de apertura, buscar el close de la ultima barra de
    # cierre de sesion previa (dia habil anterior) usando solo datos pasados.
    close_cierre_previo = pd.Series(np.nan, index=df.index)
    ultimo_cierre_val = np.nan
    dia_actual = None
    for i in range(len(df)):
        d = dias[i]
        if dia_actual is not None and d != dia_actual:
            # nuevo dia: el "ultimo cierre" disponible es el acumulado hasta ahora
            pass
        dia_actual = d
        if es_apertura[i]:
            close_cierre_previo.iloc[i] = ultimo_cierre_val
        if es_cierre_sesion[i]:
            ultimo_cierre_val = close.iloc[i]

    r = (close - close_cierre_previo) / atr.replace(0, np.nan)
    r = r.where(es_apertura)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_cierre_previo"] = close_cierre_previo
    out["r_nocturno"] = r
    out["es_apertura"] = es_apertura
    out["es_cierre_sesion"] = es_cierre_sesion
    out["open_gt_open"] = close > open_
    out["dia"] = dias
    return out


def generate_signals(df, atr_n, gap_mult, hold_bars, hora_apertura, hora_cierre):
    ind = indicators(df, atr_n, gap_mult, hold_bars, hora_apertura, hora_cierre)

    open_ = df["open"]
    close = df["close"]
    low = df["low"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_apertura = ind["es_apertura"].to_numpy()
    es_cierre_sesion = ind["es_cierre_sesion"].to_numpy()
    r = ind["r_nocturno"].to_numpy()
    dias = ind["dia"].to_numpy()

    cond_entrada_base = (
        (ind["r_nocturno"] >= gap_mult) & (close > open_) & ind["es_apertura"]
    )

    entry_low = np.nan
    entry_dia = None
    barras_en_pos = 0
    en_posicion = False

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida = False
            # (a) hold_bars barras desde la entrada
            if barras_en_pos >= hold_bars:
                salida = True
            # (b) cierre por debajo del low de la barra de apertura
            if close.iloc[i] < entry_low:
                salida = True
            # (c) cierre forzado en la ultima barra de la sesion europea
            if es_cierre_sesion[i]:
                salida = True
            # nunca mantener durante la noche: si cambia de dia, forzar salida
            if dias[i] != entry_dia:
                salida = True
            if salida:
                exits.iloc[i] = True
                en_posicion = False
                entry_low = np.nan
                entry_dia = None
                barras_en_pos = 0
                continue

        if not en_posicion and cond_entrada_base.iloc[i]:
            entries.iloc[i] = True
            en_posicion = True
            entry_low = low.iloc[i]
            entry_dia = dias[i]
            barras_en_pos = 0

    return entries, exits