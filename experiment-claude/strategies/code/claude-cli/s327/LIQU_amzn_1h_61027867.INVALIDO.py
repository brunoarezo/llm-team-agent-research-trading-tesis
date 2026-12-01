import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_cierre": (0.05, 0.50, "float"),   # cierre debe estar por debajo de este % del rango diario
    "rango_min": (1.0, 3.0, "float"),         # múltiplo de la mediana histórica de rango que debe superar el día
    "n_rango": (5, 60, "int"),                # nº de días previos para la mediana de rango
    "hold_bars": (1, 10, "int"),              # barras de la sesión siguiente antes de forzar la salida
    "hora_cierre": (12, 20, "int"),           # hora (en el índice) que corresponde a la última barra de la sesión regular
}


def _prep(df, hora_cierre):
    """Construye agregados diarios usando solo información ya conocida en cada barra."""
    dias = pd.Series(df.index.date, index=df.index)

    # Rango intradía acumulado (solo con barras ya cerradas hasta la actual, dentro del mismo día)
    day_high_running = df.groupby(dias)["high"].cummax()
    day_low_running = df.groupby(dias)["low"].cummin()
    rango_running = (day_high_running - day_low_running)

    # posición de la barra dentro del día (0 = primera barra de la sesión)
    pos_in_day = df.groupby(dias).cumcount()

    # última barra de la sesión regular: se determina por la hora de la PROPIA barra actual,
    # no por conocimiento de barras futuras.
    is_last_bar = (df.index.hour == hora_cierre)

    # agregados diarios completos (high/low/close del día), usados exclusivamente para
    # construir el historial de rangos de DÍAS ANTERIORES (se desplaza 1 día más abajo).
    daily = df.groupby(dias).agg(day_high=("high", "max"),
                                  day_low=("low", "min"),
                                  day_close=("close", "last"))
    daily["range_pct"] = (daily["day_high"] - daily["day_low"]) / daily["day_close"]
    # shift(1): la mediana de un día solo usa días estrictamente anteriores -> sin fuga de datos
    daily["median_range_pct"] = daily["range_pct"].rolling(
        window="__n__", min_periods=1
    ) if False else daily["range_pct"].rolling(0)  # placeholder, se reemplaza abajo

    return dias, rango_running, pos_in_day, is_last_bar, daily


def indicators(df, umbral_cierre, rango_min, n_rango, hold_bars, hora_cierre):
    dias = pd.Series(df.index.date, index=df.index)

    day_high_running = df.groupby(dias)["high"].cummax()
    day_low_running = df.groupby(dias)["low"].cummin()
    rango_running = (day_high_running - day_low_running)

    pos_in_day = df.groupby(dias).cumcount()
    is_last_bar = (df.index.hour == hora_cierre)

    # agregados por día (solo se usan, más abajo, desplazados 1 día -> nunca el día en curso)
    daily = df.groupby(dias).agg(day_high=("high", "max"),
                                  day_low=("low", "min"),
                                  day_close=("close", "last"))
    daily["range_pct"] = (daily["day_high"] - daily["day_low"]) / daily["day_close"]
    mediana_hist = daily["range_pct"].rolling(int(n_rango), min_periods=int(n_rango)).median().shift(1)

    # se mapea la mediana histórica (calculada solo con días PREVIOS) a cada barra intradía de ese día
    mediana_hist_intradia = mediana_hist.reindex(dias.values)
    mediana_hist_intradia.index = df.index

    pct_desde_low = (df["close"] - day_low_running) / rango_running.replace(0, np.nan)
    rango_dia_pct = rango_running / df["close"]
    umbral_rango = rango_min * mediana_hist_intradia

    out = pd.DataFrame(index=df.index)
    out["pct_desde_low"] = pct_desde_low
    out["rango_dia_pct"] = rango_dia_pct
    out["mediana_rango_hist_pct"] = mediana_hist_intradia
    out["umbral_rango_requerido"] = umbral_rango
    out["pos_in_day"] = pos_in_day.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)

    return out


def generate_signals(df, umbral_cierre, rango_min, n_rango, hold_bars, hora_cierre):
    ind = indicators(df, umbral_cierre, rango_min, n_rango, hold_bars, hora_cierre)

    dias = pd.Series(df.index.date, index=df.index)
    pos_in_day = df.groupby(dias).cumcount()

    condicion_cierre_debil = ind["pct_desde_low"] < umbral_cierre
    condicion_rango_amplio = ind["rango_dia_pct"] > ind["umbral_rango_requerido"]
    es_ultima_barra = ind["is_last_bar"] > 0.5

    entries = (es_ultima_barra & condicion_cierre_debil & condicion_rango_amplio).fillna(False)

    # salida: primera barra de la sesión siguiente, o como máximo tras hold_bars barras de esa sesión
    hold_bars_int = int(hold_bars)
    exits = (pos_in_day == 0) | (pos_in_day == (hold_bars_int - 1))
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits