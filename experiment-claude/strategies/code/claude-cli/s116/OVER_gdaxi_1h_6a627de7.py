import pandas as pd
import numpy as np

# Ventana máxima de barras en posición si no aparece la salida por horario.
# No es un parámetro libre: es solo una red de seguridad operativa.
_HOLD_MAX_BARS = 40

PARAM_SPACE = {
    "hora_cierre": (14, 19, "int"),   # hora de la barra que representa el cierre de contado (CET)
    "hora_salida": (8, 13, "int"),    # hora de la barra de salida tras la reapertura (CET)
    "vol_mult": (1.0, 3.0, "float"),  # múltiplo de volumen exigido sobre la media de esa hora
    "vol_n": (5, 30, "int"),          # nº de días hábiles usados para la media de volumen por hora
    "skip_dd": (0.01, 0.10, "float"), # caída intradía máxima tolerada antes de descartar la señal
}


def _media_volumen_misma_hora(volume, hours, vol_n):
    """
    Para cada barra, media móvil causal del volumen de las barras de la MISMA
    hora del día en los `vol_n` días hábiles ANTERIORES (excluye el día
    actual mediante shift(1)). Se calcula por separado para cada hora del
    día, respetando el orden cronológico dentro de cada subserie.
    """
    resultado = pd.Series(np.nan, index=volume.index, dtype=float)
    for h in np.unique(hours):
        mask = hours == h
        sub = volume[mask]
        baseline = sub.shift(1).rolling(vol_n, min_periods=vol_n).mean()
        resultado[mask] = baseline
    return resultado


def indicators(df, hora_cierre, hora_salida, vol_mult, vol_n, skip_dd):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    hours = df.index.hour
    dates = df.index.normalize()

    # (a) posición del cierre dentro del rango propio de la barra
    rng = high - low
    range_pos = pd.Series(
        np.where(rng.values > 0, (close.values - low.values) / np.where(rng.values > 0, rng.values, np.nan), np.nan),
        index=df.index,
    )

    # (b) actividad de tics respecto a la media histórica de esa misma hora
    vol_baseline = _media_volumen_misma_hora(volume, hours, vol_n)
    vol_ratio = volume / vol_baseline

    # (c) retorno de la sesión desde la primera barra del día (causal: usa
    # el open de la primera barra ya observada del día, nunca una futura)
    day_open = df.groupby(dates)["open"].transform("first")
    session_return = (close - day_open) / day_open

    out = pd.DataFrame(
        {
            "hour": hours,
            "range_pos": range_pos,
            "vol_ratio": vol_ratio,
            "session_return": session_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_salida, vol_mult, vol_n, skip_dd):
    ind = indicators(df, hora_cierre, hora_salida, vol_mult, vol_n, skip_dd)

    hours = ind["hour"]
    dates = df.index.normalize()

    # Barra de cierre de sesión: la barra cuya hora coincide con hora_cierre.
    es_barra_cierre = hours == hora_cierre

    cond_a = ind["range_pos"] < 0.33          # cierre en el tercio inferior del rango
    cond_b = ind["vol_ratio"] > vol_mult       # tics muy por encima de lo normal
    cond_c = ind["session_return"] >= -skip_dd  # no ha habido ya un desplome de sesión

    entries = (es_barra_cierre & cond_a & cond_b & cond_c).fillna(False)

    # Salida por horario: primera barra de cada día hábil con hora >= hora_salida
    cumple_hora_salida = hours >= hora_salida
    orden_dentro_del_dia = cumple_hora_salida.groupby(dates).cumsum()
    salida_horario = (cumple_hora_salida & (orden_dentro_del_dia == 1)).fillna(False)

    # Salida forzosa por tiempo máximo en posición (causal: solo usa el
    # índice de la última entrada ya observada, vía forward-fill).
    n = len(df)
    posiciones = np.arange(n)
    idx_entrada = pd.Series(np.where(entries.values, posiciones, np.nan), index=df.index).ffill()
    barras_desde_entrada = posiciones - idx_entrada.values
    salida_forzosa = pd.Series(
        idx_entrada.notna().values & (barras_desde_entrada >= _HOLD_MAX_BARS),
        index=df.index,
    )

    exits = (salida_horario | salida_forzosa).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits