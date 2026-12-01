import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (7, 30, "int"),
    "n_tend": (150, 550, "int"),
    "k_rango": (1.0, 2.2, "float"),
    "stop_buffer_atr": (0.1, 1.5, "float"),
    "hold_barras": (5, 40, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / n_atr, adjust=False, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, n_tend, k_rango, stop_buffer_atr, hold_barras):
    atr = _atr(df, n_atr)
    rango = df["high"] - df["low"]
    sma_tend = df["close"].rolling(window=n_tend, min_periods=n_tend).mean()

    rango_seguro = rango.replace(0, np.nan)
    pos_close_en_rango = (df["close"] - df["low"]) / rango_seguro

    es_panico = (
        (df["close"] < df["open"])
        & (rango > k_rango * atr)
        & (pos_close_en_rango < 0.33)
    ).fillna(False)

    regimen_alcista = (df["close"] > sma_tend).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango"] = rango
    out["sma_tend"] = sma_tend
    out["pos_close_en_rango"] = pos_close_en_rango
    out["es_panico"] = es_panico.astype(float)
    out["regimen_alcista"] = regimen_alcista.astype(float)
    return out


def generate_signals(df, n_atr, n_tend, k_rango, stop_buffer_atr, hold_barras):
    n = len(df)
    ind = indicators(df, n_atr, n_tend, k_rango, stop_buffer_atr, hold_barras)

    atr = ind["atr"].values
    es_panico = ind["es_panico"].values.astype(bool)
    regimen_alcista = ind["regimen_alcista"].values.astype(bool)

    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Señal de pánico válida: barra de pánico i, en régimen alcista, con ATR ya definido.
    panico_valido = es_panico & regimen_alcista & ~np.isnan(atr)

    in_position = False
    entry_idx = -1
    panic_low = np.nan
    panic_high = np.nan

    # Estado de una señal de pánico pendiente de confirmación (a lo sumo una activa a la vez,
    # ya que solo puede haber una posición abierta; ignoramos nuevos pánicos mientras se espera
    # confirmación de uno anterior o mientras hay posición abierta).
    pending = False
    pending_panic_idx = -1
    pending_panic_low = np.nan
    pending_panic_high = np.nan
    pending_bars_checked = 0
    max_espera_confirmacion = 3

    for i in range(n):
        # --- Gestión de salida si hay posición abierta ---
        if in_position:
            barras_en_pos = i - entry_idx
            salida = False

            if close[i] >= panic_high:
                salida = True
            elif close[i] < (panic_low - stop_buffer_atr * atr[entry_idx]):
                salida = True
            elif barras_en_pos >= hold_barras:
                salida = True

            if salida:
                exits[i] = True
                in_position = False
                entry_idx = -1
                panic_low = np.nan
                panic_high = np.nan
            # mientras haya posición abierta no se evalúan nuevas señales
            continue

        # --- Si hay una señal pendiente de confirmación ---
        if pending:
            pending_bars_checked += 1

            perforado = low[i] < pending_panic_low

            if perforado:
                # se anula la señal
                pending = False
                pending_panic_idx = -1
                pending_panic_low = np.nan
                pending_panic_high = np.nan
                pending_bars_checked = 0
            else:
                confirma = (low[i] >= pending_panic_low) and (close[i] > open_[i])
                if confirma:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    panic_low = pending_panic_low
                    panic_high = pending_panic_high

                    pending = False
                    pending_panic_idx = -1
                    pending_panic_low = np.nan
                    pending_panic_high = np.nan
                    pending_bars_checked = 0
                elif pending_bars_checked >= max_espera_confirmacion:
                    # se agotó la ventana de confirmación sin éxito
                    pending = False
                    pending_panic_idx = -1
                    pending_panic_low = np.nan
                    pending_panic_high = np.nan
                    pending_bars_checked = 0

        # --- Detectar nueva barra de pánico (solo si no hay posición y no hay señal pendiente) ---
        if (not in_position) and (not pending) and panico_valido[i]:
            pending = True
            pending_panic_idx = i
            pending_panic_low = low[i]
            pending_panic_high = high[i]
            pending_bars_checked = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits