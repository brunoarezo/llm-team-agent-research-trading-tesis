import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_rollover": (0, 23, "int"),
    "deriva_len": (48, 240, "int"),
    "vol_len": (24, 72, "int"),
    "vol_quantil": (0.5, 0.85, "float"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, hora_rollover, deriva_len, vol_len, vol_quantil, hold_bars):
    close = df["close"]

    # Deriva acumulada de medio plazo: signo del carry inferido del precio.
    deriva = close.pct_change(deriva_len)

    # Volatilidad realizada reciente (retornos barra a barra).
    ret1 = close.pct_change()
    vol_real = ret1.rolling(vol_len).std()

    # Cuantil móvil de la volatilidad sobre los últimos 60 días (1h -> 24 barras/día).
    ventana_60d = 60 * 24
    vol_umbral = vol_real.rolling(ventana_60d, min_periods=vol_len).quantile(vol_quantil)

    hora = df.index.hour
    es_hora_rollover = pd.Series(hora == hora_rollover, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["deriva"] = deriva
    out["vol_real"] = vol_real
    out["vol_umbral"] = vol_umbral
    out["es_hora_rollover"] = es_hora_rollover.astype(float)
    return out


def generate_signals(df, hora_rollover, deriva_len, vol_len, vol_quantil, hold_bars):
    ind = indicators(df, hora_rollover, deriva_len, vol_len, vol_quantil, hold_bars)

    deriva_favorable = ind["deriva"] > 0
    vol_calma = ind["vol_real"] < ind["vol_umbral"]
    es_hora_rollover = ind["es_hora_rollover"] > 0.5

    condiciones_validas = ind["deriva"].notna() & ind["vol_real"].notna() & ind["vol_umbral"].notna()

    entries = es_hora_rollover & deriva_favorable & vol_calma & condiciones_validas
    entries = entries.fillna(False)

    # Salida fija: hold_bars barras después de cada entrada, usando el índice posicional
    # para no depender de huecos de calendario dentro del contrato booleano.
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits