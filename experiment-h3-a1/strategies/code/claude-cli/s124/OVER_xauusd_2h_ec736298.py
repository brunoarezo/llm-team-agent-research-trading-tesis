import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),            # hora (UTC) de cierre de la ventana americana
    "hora_apertura_europea": (5, 10, "int"),   # hora (UTC) de apertura europea
    "ma_largo": (50, 300, "int"),              # periodo de la media larga (filtro de tendencia)
    "stop_atr": (1.0, 4.0, "float"),           # multiplicador de ATR para el stop
    "n_barras_salida": (4, 20, "int"),         # barras máximas en posición (salida por tiempo)
}


def _hour_grid(h):
    # Alinea cualquier hora entera al reticulado de barras de 2h (0,2,4,...,22)
    return (int(h) // 2 * 2) % 24


def indicators(df, hora_cierre, hora_apertura_europea, ma_largo, stop_atr, n_barras_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_hour = _hour_grid(hora_cierre)
    open_hour = _hour_grid(hora_apertura_europea)

    hour_idx = df.index.hour

    # Precio de referencia: último cierre observado en la barra de apertura europea
    # (propagado hacia adelante, solo con información pasada -> causal).
    anchor_price = close.where(hour_idx == open_hour).ffill()

    # Retorno acumulado de la ventana diurna cerrada (apertura europea -> cierre americano),
    # evaluado sobre barras ya cerradas.
    session_return = close / anchor_price - 1.0

    # Media móvil larga (filtro de tendencia de medio plazo).
    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()

    # ATR de 14 barras (causal).
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # Marca de barra de cierre americano (1.0 si esta barra cierra a hora_cierre).
    entry_bar_flag = (hour_idx == close_hour).astype(float)

    out = pd.DataFrame(index=df.index)
    out["anchor_price"] = anchor_price
    out["session_return"] = session_return
    out["sma_largo"] = sma_largo
    out["atr14"] = atr14
    out["entry_bar_flag"] = entry_bar_flag
    return out


def generate_signals(df, hora_cierre, hora_apertura_europea, ma_largo, stop_atr, n_barras_salida):
    ind = indicators(df, hora_cierre, hora_apertura_europea, ma_largo, stop_atr, n_barras_salida)

    is_close_bar = ind["entry_bar_flag"] == 1.0
    cond_return_negativo = ind["session_return"] < 0
    cond_tendencia_alcista = df["close"] > ind["sma_largo"]

    raw_entries = (
        is_close_bar
        & cond_return_negativo
        & cond_tendencia_alcista
        & ind["sma_largo"].notna()
        & ind["session_return"].notna()
    ).to_numpy()

    close = df["close"].to_numpy()
    atr = ind["atr14"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = close[i] < stop_level
            hit_tiempo = bars_in_trade >= n_barras_salida
            if hit_stop or hit_tiempo:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            if raw_entries[i] and not np.isnan(atr[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits