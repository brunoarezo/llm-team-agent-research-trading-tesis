import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rango_mult": (0.6, 2.0, "float"),
    "n_sesiones": (10, 40, "int"),
    "hora_apertura": (8, 9, "int"),
    "hora_cierre": (16, 17, "int"),
}


def _session_stats(df, hora_apertura, hora_cierre):
    """
    Construye, para cada sesión europea (barras con hora entre hora_apertura
    y hora_cierre, ambas inclusive), el rango (high-low) y el cierre de esa
    sesión, propagados sobre TODAS las barras de la sesión mediante
    agregacion acumulada dentro del dia (sin usar informacion futura: en
    cada barra solo se conoce el maximo/minimo/cierre de las barras de la
    sesion ya transcurridas).
    """
    idx = df.index
    horas = idx.hour
    fechas = idx.normalize()

    en_sesion = (horas >= hora_apertura) & (horas <= hora_cierre)
    es_cierre_sesion = horas == hora_cierre
    es_apertura_sesion = horas == hora_apertura

    # id de sesion: cambia cada vez que aparece una barra de apertura,
    # solo valido dentro de las barras marcadas como en_sesion
    sesion_id = pd.Series(np.where(es_apertura_sesion, 1, 0), index=idx).cumsum()
    sesion_id = sesion_id.where(en_sesion, other=np.nan)

    high_s = pd.Series(df["high"].values, index=idx)
    low_s = pd.Series(df["low"].values, index=idx)
    close_s = pd.Series(df["close"].values, index=idx)

    # maximo y minimo acumulados dentro de cada sesion (solo con barras ya vistas)
    grp = sesion_id.fillna(-1)
    run_high = high_s.groupby(grp).cummax()
    run_low = low_s.groupby(grp).cummin()

    run_high = run_high.where(en_sesion, other=np.nan)
    run_low = run_low.where(en_sesion, other=np.nan)

    return sesion_id, en_sesion, es_cierre_sesion, es_apertura_sesion, run_high, run_low, close_s, fechas


def indicators(df, rango_mult, n_sesiones, hora_apertura, hora_cierre):
    hora_apertura = int(hora_apertura)
    hora_cierre = int(hora_cierre)
    n_sesiones = int(n_sesiones)

    (sesion_id, en_sesion, es_cierre_sesion, es_apertura_sesion,
     run_high, run_low, close_s, fechas) = _session_stats(df, hora_apertura, hora_cierre)

    idx = df.index
    n = len(idx)

    rango_sesion_cerrada = pd.Series(np.nan, index=idx)
    posicion_cierre = pd.Series(np.nan, index=idx)
    umbral_rango = pd.Series(np.nan, index=idx)

    rango_val = run_high - run_low
    rango_val = rango_val.where(es_cierre_sesion, other=np.nan)

    pos_val = (close_s - run_low) / (run_high - run_low)
    pos_val = pos_val.where(es_cierre_sesion, other=np.nan)

    # historial de rangos de sesiones cerradas, en el orden en que se cierran
    rangos_cerrados = rango_val.dropna()
    # mediana movil de las ultimas n_sesiones sesiones cerradas ANTERIORES
    # (excluye la sesion actual: shift(1) sobre la serie de sesiones cerradas)
    mediana_previa = rangos_cerrados.shift(1).rolling(window=n_sesiones, min_periods=n_sesiones).median()

    rango_sesion_cerrada.loc[rango_val.dropna().index] = rango_val.dropna().values
    posicion_cierre.loc[pos_val.dropna().index] = pos_val.dropna().values
    umbral_rango.loc[mediana_previa.index] = (mediana_previa * rango_mult).values

    # forward-fill solo sobre barras ya transcurridas (no mira al futuro):
    # una vez calculado el valor de cierre de sesion, se mantiene visible
    # hasta que se calcule el siguiente cierre de sesion.
    rango_sesion_cerrada = rango_sesion_cerrada.ffill()
    posicion_cierre = posicion_cierre.ffill()
    umbral_rango = umbral_rango.ffill()

    out = pd.DataFrame({
        "rango_sesion_cerrada": rango_sesion_cerrada,
        "posicion_cierre": posicion_cierre,
        "umbral_rango": umbral_rango,
        "es_cierre_sesion": es_cierre_sesion.astype(float),
        "es_apertura_sesion": es_apertura_sesion.astype(float),
    }, index=idx)

    return out


def generate_signals(df, rango_mult, n_sesiones, hora_apertura, hora_cierre):
    hora_apertura = int(hora_apertura)
    hora_cierre = int(hora_cierre)
    n_sesiones = int(n_sesiones)

    ind = indicators(df, rango_mult, n_sesiones, hora_apertura, hora_cierre)
    idx = df.index

    es_cierre_sesion = ind["es_cierre_sesion"] > 0.5
    es_apertura_sesion = ind["es_apertura_sesion"] > 0.5

    rango_ok = ind["rango_sesion_cerrada"] < ind["umbral_rango"]
    cierre_fuerte = ind["posicion_cierre"] > 0.5

    entradas = es_cierre_sesion & rango_ok & cierre_fuerte
    entradas = entradas.fillna(False)

    salidas = es_apertura_sesion.fillna(False)

    entradas = entradas.reindex(idx, fill_value=False).astype(bool)
    salidas = salidas.reindex(idx, fill_value=False).astype(bool)

    return entradas, salidas