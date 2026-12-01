import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "descuento_min": (0.5, 5.0, "float"),
    "n_tendencia": (10, 100, "int"),
    "objetivo_pct": (0.5, 6.0, "float"),
    "stop_pct": (0.5, 6.0, "float"),
    "hora_entrada": (0, 22, "int"),
}


def _bars_per_day(df):
    # timeframe fijo 2h -> 12 barras/día
    return 12


def indicators(df, descuento_min, n_tendencia, objetivo_pct, stop_pct, hora_entrada):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    hour = idx.hour

    hora_entrada_norm = int(round(hora_entrada / 2.0) * 2) % 24

    # Media de tendencia de medio plazo
    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # Último cierre del viernes (referencia fija del fin de semana) usando solo datos pasados.
    is_friday = pd.Series(dow == 4, index=idx)
    friday_close_raw = df["close"].where(is_friday)
    friday_close_ffill = friday_close_raw.ffill()
    # Solo válido una vez que ya hubo al menos un viernes
    friday_close = friday_close_ffill.where(friday_close_ffill.notna())

    # Retorno acumulado desde el último cierre del viernes hasta la barra actual
    retorno_desde_viernes = (df["close"] / friday_close - 1.0) * 100.0

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["sma_tendencia"] = sma_tendencia
    out["friday_close"] = friday_close
    out["retorno_desde_viernes"] = retorno_desde_viernes
    out["es_hora_entrada_domingo"] = (dow == 6) & (hour == hora_entrada_norm)
    out["es_hora_salida_lunes"] = (dow == 0) & (hour == hora_entrada_norm)
    return out


def generate_signals(df, descuento_min, n_tendencia, objetivo_pct, stop_pct, hora_entrada):
    ind = indicators(df, descuento_min, n_tendencia, objetivo_pct, stop_pct, hora_entrada)

    close = df["close"]

    condicion_descuento = ind["retorno_desde_viernes"] <= -descuento_min
    condicion_tendencia = close > ind["sma_tendencia"]

    entries_raw = ind["es_hora_entrada_domingo"] & condicion_descuento & condicion_tendencia
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_i = -1

    close_vals = close.values
    entry_signal_vals = entries_raw.values
    salida_lunes_vals = ind["es_hora_salida_lunes"].values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_i = i
        else:
            precio_actual = close_vals[i]
            retorno_desde_entrada = (precio_actual / entry_price - 1.0) * 100.0

            toco_objetivo = retorno_desde_entrada >= objetivo_pct
            toco_stop = retorno_desde_entrada <= -stop_pct
            es_cierre_lunes = salida_lunes_vals[i] and i > entry_i

            if toco_objetivo or toco_stop or es_cierre_lunes:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_i = -1

    return entries, exits