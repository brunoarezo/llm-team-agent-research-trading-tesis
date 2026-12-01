import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_max": (0.010, 0.045, "float"),
    "cierre_k": (0.30, 0.85, "float"),
    "sma_estructura": (10, 60, "int"),
    "salida_barras": (1, 4, "int"),
    "hora_sesion_fin": (16, 21, "int"),
}


def _session_id(idx):
    # Un identificador de "día de sesión americana": todo lo que ocurre
    # entre un cierre de sesión (hora_sesion_fin) y el siguiente pertenece
    # a la misma sesión en curso.
    return idx.normalize()


def indicators(df, rango_max, cierre_k, sma_estructura, salida_barras, hora_sesion_fin):
    idx = df.index
    hours = idx.hour

    # Barra de cierre de la sesión americana: hora fija, no optimizable como
    # "mejor hora" -- se recorre en el espacio solo para validar robustez,
    # pero el criterio de entrada la trata como constante horaria de mercado.
    es_cierre_sesion = (hours == hora_sesion_fin)

    dia = _session_id(idx)
    dia_prev = dia.to_series(index=idx).shift(1)
    nuevo_dia = (dia.to_series(index=idx) != dia_prev) | dia_prev.isna()
    sesion_id = nuevo_dia.cumsum()

    grp = df.groupby(sesion_id)
    # High/low acumulados de la sesión EN CURSO usando solo barras ya
    # cerradas (cummax/cummin dentro del grupo, sin mirar adelante).
    high_sesion = grp["high"].cummax()
    low_sesion = grp["low"].cummin()

    rango_sesion = (high_sesion - low_sesion) / df["close"]

    rango_barra = (df["high"] - df["low"]).replace(0, np.nan)
    pos_cierre_barra = (df["close"] - df["low"]) / rango_barra
    pos_cierre_barra = pos_cierre_barra.fillna(0.5)

    sma_close = df["close"].rolling(window=sma_estructura, min_periods=sma_estructura).mean()

    barras_desde_cierre = df.groupby(sesion_id).cumcount()
    # Cuenta de barras desde el último cierre de sesión detectado; se usa
    # para localizar la barra de salida sin mirar al futuro (solo compara
    # contra el índice de sesión actual, que avanza barra a barra).
    ultimo_cierre_idx = pd.Series(np.where(es_cierre_sesion, np.arange(len(df)), np.nan), index=idx).ffill()
    barras_desde_ultimo_cierre = pd.Series(np.arange(len(df)), index=idx) - ultimo_cierre_idx

    out = pd.DataFrame(index=idx)
    out["rango_sesion"] = rango_sesion
    out["pos_cierre_barra"] = pos_cierre_barra
    out["sma_close"] = sma_close
    out["es_cierre_sesion"] = es_cierre_sesion.astype(float)
    out["barras_desde_ultimo_cierre"] = barras_desde_ultimo_cierre
    return out


def generate_signals(df, rango_max, cierre_k, sma_estructura, salida_barras, hora_sesion_fin):
    ind = indicators(df, rango_max, cierre_k, sma_estructura, salida_barras, hora_sesion_fin)

    cond_rango = ind["rango_sesion"] < rango_max
    cond_no_liquidacion = ind["pos_cierre_barra"] > cierre_k
    cond_estructura = df["close"] > ind["sma_close"]
    es_cierre_sesion = ind["es_cierre_sesion"].astype(bool)

    entries = es_cierre_sesion & cond_rango & cond_no_liquidacion & cond_estructura
    entries = entries.fillna(False)

    # Salida: 'salida_barras' barras después del último cierre de sesión
    # detectado (la apertura de la siguiente sesión americana es la barra 1
    # tras el cierre). Se calcula hacia adelante desde la marca de cierre ya
    # conocida, sin usar shift negativo ni datos futuros: en cada barra se
    # compara su propia distancia (barras_desde_ultimo_cierre) al último
    # cierre pasado.
    exits = (ind["barras_desde_ultimo_cierre"] == salida_barras) & (~es_cierre_sesion)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits