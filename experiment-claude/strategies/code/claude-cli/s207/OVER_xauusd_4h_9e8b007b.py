import pandas as pd
import numpy as np
import math

# Umbral fijo (no es parametro de busqueda) para detectar el salto de fin de
# semana en un timeframe de 4h: en dias habiles el hueco entre barras es de
# ~4h: cualquier hueco mucho mayor solo puede deberse al cierre de mercado.
GAP_FINDE_HORAS = 20.0

PARAM_SPACE = {
    "ret_n": (2, 20, "int"),
    "umbral_ret": (0.0, 0.06, "float"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (1, 10, "int"),
    "hora_corte": (0, 20, "int"),
}


def _bars_since_reopen(idx):
    """Para cada barra, cuantas barras han pasado desde la ultima reapertura
    de mercado (deteccion causal: solo mira el hueco con la barra ANTERIOR)."""
    ts = pd.Series(idx, index=idx)
    gap_horas = ts.diff().dt.total_seconds() / 3600.0
    gap_horas = gap_horas.fillna(0.0)
    es_reapertura = gap_horas > GAP_FINDE_HORAS
    grupo_semana = es_reapertura.cumsum()
    bars_since = grupo_semana.groupby(grupo_semana).cumcount()
    bars_since.index = idx
    return gap_horas, bars_since


def indicators(df, ret_n, umbral_ret, ma_n, hold_bars, hora_corte):
    idx = pd.DatetimeIndex(df.index)
    close = df["close"]

    # Retorno acumulado de las ultimas ret_n barras (solo pasado: pct_change
    # con periodo positivo compara con close.shift(ret_n)).
    ret_acum = close.pct_change(periods=ret_n)

    # Media movil de fondo (ventana trasera, sin center=True).
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Deteccion causal de la reapertura de mercado y barras transcurridas
    # desde entonces.
    gap_horas, bars_since_reopen = _bars_since_reopen(idx)

    # Ultimo tramo del viernes: dia de la semana == viernes (4) y hora de la
    # propia barra >= hora_corte. Es un atributo de calendario de la barra
    # actual, no informacion futura.
    es_viernes_tardio = ((idx.dayofweek == 4) & (idx.hour >= hora_corte)).astype(int)
    es_viernes_tardio = pd.Series(es_viernes_tardio, index=df.index)

    sobreextendido = (ret_acum >= umbral_ret).astype(float)
    objetivo_salida = (bars_since_reopen == hold_bars).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["ma"] = ma
    out["gap_horas"] = gap_horas
    out["bars_since_reopen"] = bars_since_reopen
    out["es_viernes_tardio"] = es_viernes_tardio
    out["sobreextendido"] = sobreextendido
    out["objetivo_salida"] = objetivo_salida
    return out


def generate_signals(df, ret_n, umbral_ret, ma_n, hold_bars, hora_corte):
    ind = indicators(df, ret_n, umbral_ret, ma_n, hold_bars, hora_corte)

    es_viernes_tardio = ind["es_viernes_tardio"].astype(bool)
    no_sobreextendido = ind["ret_acum"] < umbral_ret
    estructura_intacta = df["close"] > ind["ma"]

    entries = es_viernes_tardio & no_sobreextendido & estructura_intacta
    entries = entries.fillna(False)

    exits = ind["bars_since_reopen"] == hold_bars
    exits = exits.fillna(False)

    return entries, exits