import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_tramo": (0.1, 0.5, "float"),
    "barras_viernes": (3, 12, "int"),
    "hold_bars": (2, 24, "int"),
}


def _friday_session_stats(df, barras_viernes):
    """Para cada barra, calcula estadísticos de la sesión del viernes
    usando únicamente barras ya cerradas hasta la barra actual (sin futuro).
    Devuelve: es_viernes, es_lunes, high_viernes, low_viernes,
    close_viernes_actual, tramo (close-low)/(high-low) sobre ventana rolling
    de 'barras_viernes' barras dentro del propio día de viernes.
    """
    dow = df.index.dayofweek  # lunes=0 ... viernes=4, domingo=6

    es_viernes = pd.Series(dow == 4, index=df.index)
    es_lunes = pd.Series(dow == 0, index=df.index)

    # Rolling high/low/close sobre las ultimas barras_viernes barras (incluye actual),
    # solo tiene sentido cuando estamos dentro del viernes.
    roll_high = df["high"].rolling(window=barras_viernes, min_periods=barras_viernes).max()
    roll_low = df["low"].rolling(window=barras_viernes, min_periods=barras_viernes).min()
    rango = roll_high - roll_low
    # evitar division por cero
    rango_safe = rango.replace(0, np.nan)
    tramo = (df["close"] - roll_low) / rango_safe

    return es_viernes, es_lunes, roll_high, roll_low, tramo


def indicators(df, umbral_tramo, barras_viernes, hold_bars):
    es_viernes, es_lunes, roll_high, roll_low, tramo = _friday_session_stats(df, barras_viernes)

    # Retorno del viernes sobre la ventana usada (close actual vs close de
    # barras_viernes barras atras), solo valido dentro del viernes.
    retorno_ventana = df["close"] / df["close"].shift(barras_viernes) - 1.0

    # Para cada barra marcamos los valores "congelados" de la ultima barra
    # del viernes: se propagan hacia adelante (ffill) para que el lunes
    # pueda leer, sin look-ahead, lo que ya cerro el viernes.
    ultimo_tramo_viernes = tramo.where(es_viernes).ffill()
    ultimo_retorno_viernes = retorno_ventana.where(es_viernes).ffill()
    ultimo_high_viernes = roll_high.where(es_viernes).ffill()
    ultimo_low_viernes = roll_low.where(es_viernes).ffill()
    ultimo_close_viernes = df["close"].where(es_viernes).ffill()

    out = pd.DataFrame(index=df.index)
    out["es_viernes"] = es_viernes
    out["es_lunes"] = es_lunes
    out["tramo_rolling"] = tramo
    out["retorno_ventana"] = retorno_ventana
    out["ultimo_tramo_viernes"] = ultimo_tramo_viernes
    out["ultimo_retorno_viernes"] = ultimo_retorno_viernes
    out["ultimo_high_viernes"] = ultimo_high_viernes
    out["ultimo_low_viernes"] = ultimo_low_viernes
    out["ultimo_close_viernes"] = ultimo_close_viernes
    return out


def generate_signals(df, umbral_tramo, barras_viernes, hold_bars):
    ind = indicators(df, umbral_tramo, barras_viernes, hold_bars)

    es_lunes = ind["es_lunes"]
    # Primera barra del lunes de cada semana: es lunes y la barra anterior
    # (ultima barra del viernes, ya cerrada) no es lunes.
    es_lunes_anterior = es_lunes.shift(1).fillna(False).infer_objects(copy=False)
    primera_barra_lunes = es_lunes & (~es_lunes_anterior)

    condicion_tramo = ind["ultimo_tramo_viernes"] <= umbral_tramo
    condicion_retorno_negativo = ind["ultimo_retorno_viernes"] < 0.0

    entries = primera_barra_lunes & condicion_tramo & condicion_retorno_negativo
    entries = entries.fillna(False)

    # Nivel de referencia (maximo del rango del viernes) para la salida
    # anticipada: se fija en la barra de entrada y se mantiene constante
    # durante el hold usando ffill solo desde la barra de entrada.
    nivel_referencia = ind["ultimo_high_viernes"].where(entries).ffill()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.where(entries.values)[0]
    close_vals = df["close"].values

    for pos in idx_entradas:
        salida_tiempo = pos + hold_bars
        limite = min(salida_tiempo, n - 1)
        nivel = nivel_referencia.iloc[pos]

        salida_hecha = False
        for j in range(pos + 1, limite + 1):
            if not np.isnan(nivel) and close_vals[j] > nivel:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[limite] = True

    return entries, exits