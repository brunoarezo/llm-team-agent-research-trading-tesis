import pandas as pd
import numpy as np

PARAM_SPACE = {
    "low_len": (10, 150, "int"),
    "barras_reclamo": (1, 6, "int"),
    "hold_max": (3, 40, "int"),
    "salida_atr": (1.0, 4.0, "float"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, low_len, barras_reclamo, hold_max, salida_atr):
    low = df["low"]
    close = df["close"]

    # L: mínimo de las `low_len` barras PREVIAS a la actual (no incluye la barra en curso).
    donch_low = low.shift(1).rolling(low_len, min_periods=low_len).min()

    # Media simple de `low_len` barras del cierre: objetivo de retorno a la media.
    sma_close = close.rolling(low_len, min_periods=low_len).mean()

    # ATR(20) fijo, usado para la invalidación.
    atr = _atr(df, 20)

    # Barrido: el mínimo de la barra actual perfora L.
    swept = (low < donch_low) & donch_low.notna()

    # Nivel de L vigente en el momento del barrido, propagado hacia adelante
    # como máximo `barras_reclamo` barras (incluida la del barrido) -> ventana de reclamo.
    level_at_sweep = donch_low.where(swept)
    reclaim_level = level_at_sweep.ffill(limit=max(int(barras_reclamo) - 1, 0))
    # Solo vale dentro de la ventana de reclamo: si el barrido fue anterior a esa
    # ventana, reclaim_level ya es NaN por el límite del ffill.
    reclaim_active = reclaim_level.notna()

    # Mínimo real alcanzado en el barrido (para la invalidación por ATR), propagado
    # igual que el nivel de reclamo dentro de la ventana.
    low_at_sweep = low.where(swept)
    sweep_low_level = low_at_sweep.ffill(limit=max(int(barras_reclamo) - 1, 0))

    out = pd.DataFrame(index=df.index)
    out["donch_low"] = donch_low
    out["sma_close"] = sma_close
    out["atr"] = atr
    out["swept"] = swept.astype(float)
    out["reclaim_level"] = reclaim_level
    out["reclaim_active"] = reclaim_active.astype(float)
    out["sweep_low_level"] = sweep_low_level
    return out


def generate_signals(df, low_len, barras_reclamo, hold_max, salida_atr):
    close = df["close"]
    ind = indicators(df, low_len, barras_reclamo, hold_max, salida_atr)

    # --- Entrada: recompra del barrido ---
    # Solo entra cuando el cierre YA volvió por encima de L dentro de la ventana
    # de reclamo (nunca mientras sigue cayendo, porque entonces close <= reclaim_level).
    entries = ind["reclaim_active"].astype(bool) & (close > ind["reclaim_level"])
    entries = entries.fillna(False)

    # Nivel de referencia del barrido que originó cada entrada, propagado hacia
    # adelante como máximo `hold_max` barras (duración máxima de la operación),
    # para poder evaluar la invalidación mientras la posición está abierta.
    entry_sweep_low = ind["sweep_low_level"].where(entries)
    trade_sweep_low = entry_sweep_low.ffill(limit=int(hold_max))

    # --- Salidas ---
    # 1) Objetivo: retorno a la media (cierre supera la SMA de low_len barras).
    exit_mean_reversion = close > ind["sma_close"]

    # 2) Invalidación: el cierre cae por debajo del mínimo del barrido menos
    #    salida_atr * ATR(20).
    invalidation_level = trade_sweep_low - salida_atr * ind["atr"]
    exit_invalidation = close < invalidation_level
    exit_invalidation = exit_invalidation.fillna(False)

    # 3) Tiempo máximo en la posición: hold_max barras desde la entrada.
    exit_time = entries.shift(hold_max, fill_value=False)

    exits = exit_mean_reversion.fillna(False) | exit_invalidation | exit_time

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits