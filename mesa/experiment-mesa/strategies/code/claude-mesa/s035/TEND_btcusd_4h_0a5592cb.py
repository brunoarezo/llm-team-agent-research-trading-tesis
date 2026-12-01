import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_pull": (0.8, 4.2, "float"),
    "w_struct": (30, 120, "int"),
    "hold_max": (6, 18, "int"),
}


def indicators(df, k_pull, w_struct, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Techo de la ventana cerrada (t-12..t-1), sin solapar la barra actual
    hh12 = close.shift(1).rolling(window=12, min_periods=12).max()

    # Rango verdadero y ATR30 (t-30..t-1), cerrado en t-1
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr30 = tr.shift(1).rolling(window=30, min_periods=30).mean()

    # Profundidad del retroceso en rangos verdaderos
    pull = (hh12 - close) / atr30.clip(lower=1e-8)

    # Ancla estructural: SMA de ventana w_struct
    w = int(w_struct)
    sma_w = close.rolling(window=w, min_periods=w).mean()
    half = max(int(w // 2), 1)
    sma_w_half_ago = sma_w.shift(half)

    regime_price_above = close > sma_w
    regime_anchor_rising = sma_w > sma_w_half_ago
    regime_ok = regime_price_above & regime_anchor_rising

    # SMA de salida de 12 barras (constante, no optimizada)
    sma_exit = close.rolling(window=12, min_periods=12).mean()

    out = pd.DataFrame(index=df.index)
    out["hh12"] = hh12
    out["atr30"] = atr30
    out["pull"] = pull
    out["sma_w"] = sma_w
    out["sma_w_half_ago"] = sma_w_half_ago
    out["regime_ok"] = regime_ok.astype(float)
    out["sma_exit12"] = sma_exit
    return out


def generate_signals(df, k_pull, w_struct, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k_pull, w_struct, hold_max)
    pull = ind["pull"]
    regime_ok = ind["regime_ok"] == 1.0
    sma_exit12 = ind["sma_exit12"]

    hh12_valid = close.shift(1).rolling(window=12, min_periods=12).count() == 12
    atr_valid = ind["atr30"].notna()
    w = int(w_struct)
    half = max(int(w // 2), 1)
    sma_valid = ind["sma_w"].notna() & ind["sma_w_half_ago"].notna()
    exit_sma_valid = sma_exit12.notna()

    raw_entry_cond = (pull >= k_pull) & regime_ok & hh12_valid & atr_valid & sma_valid

    below_sma_exit = close < sma_exit12

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    hold_max_i = int(hold_max)

    i = 0
    while i < n:
        if not in_position:
            # evaluar condición de entrada en el cierre de la barra i (si es evaluable)
            if raw_entry_cond.iloc[i]:
                exec_idx = i + 1
                if exec_idx >= n:
                    i += 1
                    continue
                # Si la barra de ejecución cayera en hora de bróker 00:00, posterga a 04:00
                # y re-evalúa la condición en el cierre de la barra 00:00 (la propia barra i
                # cuando su índice horario es 00:00, ya que exec_idx apunta a la barra 00:00).
                exec_hour = df.index[exec_idx].hour if hasattr(df.index, "hour") else None
                if exec_hour == 0:
                    # re-evaluar condición en el cierre de la barra de hora 00:00 (exec_idx)
                    if exec_idx < n and raw_entry_cond.iloc[exec_idx]:
                        new_exec_idx = exec_idx + 1
                        if new_exec_idx >= n:
                            i += 1
                            continue
                        entries.iloc[new_exec_idx] = True
                        in_position = True
                        entry_idx = new_exec_idx
                        i = new_exec_idx
                    else:
                        # condición ya no se cumple: entrada cancelada
                        i += 1
                        continue
                else:
                    entries.iloc[exec_idx] = True
                    in_position = True
                    entry_idx = exec_idx
                    i = exec_idx
            else:
                i += 1
        else:
            # buscar salida: primer cierre con close < sma_exit12, o agotar hold_max barras
            bars_held = i - entry_idx
            exit_signal_bar = None

            if exit_sma_valid.iloc[i] and below_sma_exit.iloc[i]:
                exit_signal_bar = i
            elif bars_held >= hold_max_i:
                exit_signal_bar = i

            if exit_signal_bar is not None:
                exec_idx = exit_signal_bar + 1
                if exec_idx >= n:
                    # no hay barra para ejecutar la salida; cerrar en la última disponible
                    in_position = False
                    i += 1
                    continue
                exec_hour = df.index[exec_idx].hour if hasattr(df.index, "hour") else None
                if exec_hour == 0:
                    new_exec_idx = exec_idx + 1
                    if new_exec_idx >= n:
                        in_position = False
                        i += 1
                        continue
                    exits.iloc[new_exec_idx] = True
                    in_position = False
                    i = new_exec_idx
                else:
                    exits.iloc[exec_idx] = True
                    in_position = False
                    i = exec_idx
            else:
                i += 1

    return entries, exits