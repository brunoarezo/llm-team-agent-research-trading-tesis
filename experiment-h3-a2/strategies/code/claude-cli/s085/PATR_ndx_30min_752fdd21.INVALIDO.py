import numpy as np
import pandas as pd
from datetime import time

PARAM_SPACE = {
    "k_cierre": (1, 6, "int"),        # barras finales del día usadas para medir el desequilibrio de cierre
    "m_atr": (0.1, 2.5, "float"),     # múltiplo de ATR/barra exigido en la caída de cierre
    "atr_n": (5, 30, "int"),          # período del ATR
    "sma_regime": (20, 200, "int"),   # período de la SMA de régimen
    "hold_max": (1, 10, "int"),       # barras máximas de espera para la salida forzosa por tiempo
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, k_cierre, m_atr, atr_n, sma_regime, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_n)
    atr_pct = atr / close  # ATR normalizado, expresado como retorno por barra

    # Retorno acumulado de las últimas k_cierre barras (solo pasado, sin shift negativo)
    ret_k = close / close.shift(k_cierre) - 1.0

    # Umbral de caída equivalente a m_atr veces el ATR por barra, escalado a k_cierre barras
    threshold = -m_atr * atr_pct * k_cierre

    # Cierre débil: dónde queda el close dentro del rango de la propia barra
    mid_range = (high + low) / 2.0
    weak_close_dist = close - mid_range  # negativo => cierre en la mitad inferior del rango

    sma = close.rolling(sma_regime, min_periods=sma_regime).mean()

    # Barras que representan el cierre de contado (16:00 ET, bar-end label) y la primera
    # barra completa tras la reapertura (9:30-10:00 ET, se completa a las 10:00, bar-end label).
    # Se determinan por el reloj de la sesión, información conocida de antemano: no es look-ahead.
    idx_time = df.index.time
    is_close_bar = pd.Series(idx_time == time(16, 0), index=df.index)
    is_reopen_bar = pd.Series(idx_time == time(10, 0), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr_pct"] = atr_pct
    out["ret_k"] = ret_k
    out["drop_threshold"] = threshold
    out["weak_close_dist"] = weak_close_dist
    out["sma_regime"] = sma
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_reopen_bar"] = is_reopen_bar.astype(float)
    return out


def generate_signals(df, k_cierre, m_atr, atr_n, sma_regime, hold_max):
    ind = indicators(df, k_cierre, m_atr, atr_n, sma_regime, hold_max)
    close = df["close"]

    is_close_bar = ind["is_close_bar"] > 0.5
    is_reopen_bar = ind["is_reopen_bar"] > 0.5

    # Caída de cierre: el retorno de las últimas k_cierre barras cae por debajo del umbral
    # negativo derivado del ATR (esto ya implica que el retorno es negativo, sin contradicción).
    cond_drop = ind["ret_k"] < ind["drop_threshold"]

    # Cierre débil: el precio cierra en la mitad inferior del rango de esa barra (ejecución a precio)
    cond_weak = ind["weak_close_dist"] < 0.0

    # Filtro de régimen: no comprar inventario si el mercado está por debajo de su tendencia de fondo
    cond_regime = close > ind["sma_regime"]

    valid = ind["ret_k"].notna() & ind["drop_threshold"].notna() & ind["sma_regime"].notna()

    entries = is_close_bar & cond_drop & cond_weak & cond_regime & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]
    reopen_positions = np.where(is_reopen_bar.values)[0]

    for pos in entry_positions:
        limit = min(pos + hold_max, n - 1)
        j = np.searchsorted(reopen_positions, pos + 1, side="left")
        if j < len(reopen_positions) and reopen_positions[j] <= limit:
            exit_pos = reopen_positions[j]
        else:
            exit_pos = limit  # salida forzosa por tiempo: no hubo reapertura dentro de hold_max
        exits.iloc[exit_pos] = True

    return entries, exits