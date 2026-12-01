import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_jump": (0.3, 2.5, "float"),
    "vol_cap": (0.08, 0.30, "float"),
    "hold_max": (4, 24, "int"),
}

_ATR_WIN = 30
_RV_WIN = 200
_RV_ANN = math.sqrt(1542)
_SMA_WIN = 6


def indicators(df, k_jump, vol_cap, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR30 cerrado en t-1: ventana de 30 TR que termina en t-1, no incluye la barra actual.
    atr30 = tr.rolling(_ATR_WIN).mean().shift(1)

    # Desplazamiento de la barra evaluada.
    jump = (close - prev_close) / atr30.clip(lower=1e-8)

    log_ret = np.log(close / prev_close)
    # rv200 cerrada en t-1: ventana de 200 log-retornos que termina en t-1.
    rv200 = log_ret.rolling(_RV_WIN).std().shift(1) * _RV_ANN

    # SMA de los 6 cierres que terminan en la barra actual (incluye la barra actual).
    sma6 = close.rolling(_SMA_WIN).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr30"] = atr30
    out["jump"] = jump
    out["rv200"] = rv200
    out["sma6"] = sma6
    return out


def generate_signals(df, k_jump, vol_cap, hold_max):
    ind = indicators(df, k_jump, vol_cap, hold_max)

    n = len(df)
    close = df["close"].values
    jump = ind["jump"].values
    rv200 = ind["rv200"].values
    sma6 = ind["sma6"].values

    idx = df.index
    if hasattr(idx, "hour"):
        hour = np.asarray(idx.hour)
    else:
        hour = np.full(n, -1)  # sin información horaria: nunca coincide con 00:00

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    pending_entry_check_idx = -1   # barra en la que se re-evalúa la entrada postergada
    pending_entry_exec_idx = -1    # barra en la que se ejecutaría la entrada

    pending_exit_exec_idx = -1     # barra en la que se ejecutaría la salida

    min_bars_entry = max(_ATR_WIN, _RV_WIN) + 1

    for i in range(n):
        # 1) Re-evaluar entrada postergada (cierre de la barra de hora 00:00).
        if pending_entry_check_idx == i:
            valid = (
                i >= min_bars_entry
                and not np.isnan(jump[i])
                and not np.isnan(rv200[i])
            )
            confirmed = valid and (jump[i] >= k_jump) and (rv200[i] <= vol_cap)
            if not confirmed:
                pending_entry_exec_idx = -1
            pending_entry_check_idx = -1

        # 2) Ejecutar entrada programada en esta barra.
        if pending_entry_exec_idx == i and not in_position:
            entries[i] = True
            in_position = True
            entry_idx = i
            pending_entry_exec_idx = -1

        # 3) Ejecutar salida programada en esta barra.
        if pending_exit_exec_idx == i and in_position:
            exits[i] = True
            in_position = False
            entry_idx = -1
            pending_exit_exec_idx = -1

        # 4) Mientras hay posición abierta: evaluar condiciones de salida.
        if in_position and pending_exit_exec_idx == -1 and i >= entry_idx:
            trigger = False
            if not np.isnan(sma6[i]) and close[i] < sma6[i]:
                trigger = True
            if (i - entry_idx) >= hold_max:
                trigger = True

            if trigger:
                exec_idx = i + 1
                if exec_idx < n:
                    if hour[exec_idx] == 0:
                        exec_idx += 1
                    if exec_idx < n:
                        pending_exit_exec_idx = exec_idx

        # 5) Sin posición y sin orden de entrada pendiente: evaluar entrada.
        if (
            not in_position
            and pending_entry_exec_idx == -1
            and pending_entry_check_idx == -1
            and i >= min_bars_entry
            and not np.isnan(jump[i])
            and not np.isnan(rv200[i])
        ):
            if (jump[i] >= k_jump) and (rv200[i] <= vol_cap):
                exec_idx = i + 1
                if exec_idx < n:
                    if hour[exec_idx] == 0:
                        pending_entry_check_idx = exec_idx
                        pending_entry_exec_idx = exec_idx + 1
                    else:
                        pending_entry_exec_idx = exec_idx

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s