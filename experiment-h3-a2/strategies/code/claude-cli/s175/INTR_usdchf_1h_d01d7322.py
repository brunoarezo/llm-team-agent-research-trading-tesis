import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (5, 11, "int"),
    "hold_bars": (2, 8, "int"),
    "asia_lookback_bars": (4, 12, "int"),
    "umbral_asia": (0.0005, 0.005, "float"),
    "dia_min": (0, 2, "int"),
}


def indicators(df, hora_entrada, hold_bars, asia_lookback_bars, umbral_asia, dia_min):
    close = df["close"]

    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    # Retorno de la sesión asiática ya cerrada: usa solo cierres pasados
    # (close.shift(1) = última barra cerrada, close.shift(1+asia_lookback_bars)
    # = cierre de referencia asia_lookback_bars barras antes de esa).
    ultimo_cierre = close.shift(1)
    cierre_referencia = close.shift(1 + asia_lookback_bars)
    asian_return = (ultimo_cierre - cierre_referencia) / cierre_referencia

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["weekday"] = weekday
    out["asian_return"] = asian_return
    return out


def generate_signals(df, hora_entrada, hold_bars, asia_lookback_bars, umbral_asia, dia_min):
    ind = indicators(df, hora_entrada, hold_bars, asia_lookback_bars, umbral_asia, dia_min)

    hour = ind["hour"]
    weekday = ind["weekday"]
    asian_return = ind["asian_return"]

    dia_max = dia_min + 2  # ventana de 3 días de semana (por defecto: martes-jueves)

    dia_ok = (weekday >= dia_min) & (weekday <= dia_max)
    hora_ok = hour == hora_entrada
    asia_ok = (asian_return < 0) | (asian_return.abs() < umbral_asia)
    datos_ok = asian_return.notna()

    entries = (dia_ok & hora_ok & asia_ok & datos_ok).fillna(False).astype(bool)

    # Salida fija hold_bars barras después de la entrada (sin usar información futura:
    # el valor en t proviene de entries en t-hold_bars, ya conocido en ese momento).
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits