import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ret_min": (0.5, 4.0, "float"),
}


def _session_bounds(idx):
    """Devuelve, para cada barra, la hora (HH:MM) de su timestamp."""
    return idx.strftime("%H:%M")


def indicators(df, atr_n, ret_min):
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

    horas = _session_bounds(df.index)
    hora_apertura = pd.Series(horas, index=df.index).mode().iloc[0] if False else None

    # Detectar automáticamente hora de apertura y cierre de la sesión americana
    # a partir de las horas más frecuentes de la primera y última barra de cada
    # día hábil presente en el índice (dato ya cerrado, no anticipa nada futuro).
    dias = pd.Series(df.index.date, index=df.index)
    primera_hora = df.groupby(dias.values).apply(lambda g: g.index[0])
    ultima_hora = df.groupby(dias.values).apply(lambda g: g.index[-1])
    hora_apertura_str = pd.Series([t.strftime("%H:%M") for t in primera_hora]).mode().iloc[0]
    hora_cierre_str = pd.Series([t.strftime("%H:%M") for t in ultima_hora]).mode().iloc[0]

    es_apertura = pd.Series(horas == hora_apertura_str, index=df.index)
    es_cierre = pd.Series(horas == hora_cierre_str, index=df.index)

    # Precio de apertura de la sesión vigente (propagado hacia adelante desde
    # la barra de apertura de ese mismo día, ya cerrada en ese instante).
    open_sesion = open_.where(es_apertura).ffill()

    # Retorno de la sesión completa medido en la barra de cierre, usando solo
    # el open de esa misma sesión (ya conocido) y el close actual (la propia
    # barra de cierre, que en ese instante ya está cerrada).
    ret_sesion = (close - open_sesion) / open_sesion

    # Normalizado por ATR en unidades relativas (ATR% respecto al open de la
    # sesión) para que ret_min sea comparable entre regímenes de volatilidad.
    atr_rel = atr / open_sesion
    ret_sesion_atr = ret_sesion / atr_rel.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hora_apertura_flag"] = es_apertura.astype(int)
    out["hora_cierre_flag"] = es_cierre.astype(int)
    out["open_sesion"] = open_sesion
    out["ret_sesion"] = ret_sesion
    out["ret_sesion_atr"] = ret_sesion_atr
    return out


def generate_signals(df, atr_n, ret_min):
    ind = indicators(df, atr_n, ret_min)

    es_cierre = ind["hora_cierre_flag"] == 1
    es_apertura = ind["hora_apertura_flag"] == 1

    # Filtro de dislocación: no comprar el cierre si la sesión completa que
    # acaba de terminar (open->close, ambos ya cerrados en la barra de cierre)
    # tuvo una caída extrema en unidades de ATR.
    condicion_no_dislocada = ind["ret_sesion_atr"] > (-ret_min)

    entries = es_cierre & condicion_no_dislocada.fillna(False)

    # Salida: siguiente barra de apertura de sesión americana (hold fijo).
    exits = es_apertura

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits