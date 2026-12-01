import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_pull": (1.0, 4.0, "float"),
    "w_struct": (50, 250, "int"),
    "hold_max": (6, 18, "int"),
}

def indicators(df, k_pull, w_struct, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Techo de la ventana cerrada (no solapa la barra de decisión): max de close en t-12..t-1
    hh12 = close.shift(1).rolling(window=12, min_periods=12).max()

    # True range y ATR30 cerrado en t-1
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr30 = tr.shift(1).rolling(window=30, min_periods=30).mean()

    pull = (hh12 - close) / atr30.clip(lower=1e-8)

    sma_w = close.rolling(window=w_struct, min_periods=w_struct).mean()
    half = max(int(w_struct // 2), 1)
    sma_w_prev_half = sma_w.shift(half)

    struct_above = close > sma_w
    struct_rising = sma_w > sma_w_prev_half
    regime_gate = struct_above & struct_rising

    sma12 = close.rolling(window=12, min_periods=12).mean()
    exit_cond = close < sma12

    out = pd.DataFrame(index=df.index)
    out["hh12"] = hh12
    out["atr30"] = atr30
    out["pull"] = pull
    out["sma_w"] = sma_w
    out["sma_w_prev_half"] = sma_w_prev_half
    out["struct_above"] = struct_above
    out["struct_rising"] = struct_rising
    out["regime_gate"] = regime_gate
    out["sma12"] = sma12
    out["exit_cond"] = exit_cond
    return out


def generate_signals(df, k_pull, w_struct, hold_max):
    ind = indicators(df, k_pull, w_struct, hold_max)

    n = len(df)
    idx = df.index

    pull = ind["pull"]
    regime_gate = ind["regime_gate"]
    exit_cond = ind["exit_cond"]

    valid = pull.notna() & regime_gate.notna()
    entry_cond_raw = (pull >= k_pull) & regime_gate & valid

    hours = idx.hour if hasattr(idx, "hour") else pd.Series(idx).dt.hour

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    bars_held = 0
    pending_entry_check = False  # señal detectada en t, se ejecuta en apertura de t+1 (o t+2 si t+1 es 00:00)

    entry_signal_at = [False] * n  # condicion evaluada al cierre de la barra i

    for i in range(n):
        entry_signal_at[i] = bool(entry_cond_raw.iloc[i]) if not pd.isna(entry_cond_raw.iloc[i]) else False

    i = 0
    while i < n:
        if in_position:
            bars_held += 1
            # condicion de salida (i): close < sma12 en la barra actual (cierre ya evaluado al llegar aqui)
            exit_trigger = bool(exit_cond.iloc[i]) if not pd.isna(exit_cond.iloc[i]) else False
            time_trigger = bars_held >= hold_max

            if exit_trigger or time_trigger:
                # ejecutar en la apertura de la barra siguiente; si esa barra es 00:00, postergar a 04:00
                exec_idx = i + 1
                if exec_idx < n:
                    h = int(hours[exec_idx]) if not hasattr(hours, "iloc") else int(hours.iloc[exec_idx])
                    if h == 0:
                        exec_idx = exec_idx + 1
                    if exec_idx < n:
                        exits.iloc[exec_idx] = True
                        in_position = False
                        bars_held = 0
            i += 1
            continue

        # no en posicion: evaluar entrada en el cierre de la barra i
        if entry_signal_at[i]:
            exec_idx = i + 1
            if exec_idx < n:
                h = int(hours[exec_idx]) if not hasattr(hours, "iloc") else int(hours.iloc[exec_idx])
                if h == 0:
                    # postergar a la barra de 04:00, re-evaluando la condicion al cierre de la barra 00:00
                    check_idx = exec_idx
                    reeval_ok = bool(entry_cond_raw.iloc[check_idx]) if check_idx < n and not pd.isna(entry_cond_raw.iloc[check_idx]) else False
                    exec_idx = exec_idx + 1
                    if reeval_ok and exec_idx < n:
                        entries.iloc[exec_idx] = True
                        in_position = True
                        bars_held = 0
                        i = exec_idx
                        continue
                    else:
                        i += 1
                        continue
                else:
                    entries.iloc[exec_idx] = True
                    in_position = True
                    bars_held = 0
                    i = exec_idx
                    continue
        i += 1

    return entries, exits