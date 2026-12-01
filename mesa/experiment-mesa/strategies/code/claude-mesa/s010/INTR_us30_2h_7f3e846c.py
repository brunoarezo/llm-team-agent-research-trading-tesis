import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "w_scale": (60, 500, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, w_scale, hold_max):
    # hold_max no participa en el cálculo de los indicadores continuos
    # (solo determina la duración de la tenencia en generate_signals),
    # pero se declara para mantener la firma idéntica a PARAM_SPACE.
    close = df["close"]
    open_ = df["open"]

    # log retorno barra a barra, solo con información ya cerrada.
    log_ret = np.log(close / close.shift(1))

    # s = media de |log retorno| sobre w_scale barras cuyo cierre es
    # ESTRICTAMENTE anterior a la barra evaluada (shift(1) antes del rolling).
    s = log_ret.abs().shift(1).rolling(window=w_scale, min_periods=w_scale).mean()

    # r = log(cierre/apertura) de la propia barra.
    r = np.log(close / open_)

    # z adimensional = r / s
    z = r / s

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "s": s,
            "r": r,
            "z": z,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_scale, hold_max):
    ind = indicators(df, w_scale, hold_max)
    s = ind["s"]
    z = ind["z"]

    n = len(df)
    hours = df.index.hour.values
    opens = df["open"].values
    closes = df["close"].values
    s_vals = s.values
    z_vals = z.values

    is_1600 = (hours == 16)

    # z en la barra de 16:00 de cada sesión operable; se propaga causalmente
    # (ffill) solo para poder comparar la sesión actual con la última barra
    # de 16:00 CONOCIDA (sesión operable anterior), sin usar fecha-1.
    z_1600 = pd.Series(np.where(is_1600, z_vals, np.nan), index=df.index)
    z_1600_filled = z_1600.ffill()
    prev_1600_z = z_1600_filled.shift(1)

    Z_THRESH = 1.2
    STOP_MULT = 4.0

    entry_raw = is_1600 & (z_vals >= Z_THRESH)
    prev_below = (prev_1600_z < Z_THRESH).values
    prev_known = prev_1600_z.notna().values
    entry_signal = entry_raw & prev_below & prev_known

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    i = 0
    while i < n - 1:
        if (not in_position) and entry_signal[i]:
            entry_idx = i + 1  # primera apertura operable posterior a la señal (18:00)

            if entry_idx >= n:
                break

            entry_s = s_vals[i]
            entry_open = opens[entry_idx]

            if (not np.isfinite(entry_s)) or (not np.isfinite(entry_open)) or entry_open <= 0:
                i = entry_idx
                continue

            # Si la apertura de entrada ya satisface la condición de salida
            # (log(open/open)=0 <= -STOP_MULT*s), la señal se cancela.
            if 0.0 <= -STOP_MULT * entry_s:
                i = entry_idx
                continue

            entries[entry_idx] = True
            in_position = True

            hold_limit = entry_idx + hold_max  # índice teórico de salida por tenencia
            exit_idx = None

            j = entry_idx
            last_check = min(hold_limit - 1, n - 1)
            while j <= last_check:
                close_j = closes[j]
                if np.isfinite(close_j):
                    cond = np.log(close_j / entry_open) <= -STOP_MULT * entry_s
                    if cond:
                        if hours[j] == 0:
                            # barra de 00:00 válida para calcular, vetada para ejecutar:
                            # se ejecuta en la primera barra operable posterior.
                            jj = j + 1
                            while jj < n and hours[jj] == 0:
                                jj += 1
                            exit_idx = jj if jj < n else None
                        else:
                            exit_idx = j
                        break
                j += 1

            if exit_idx is None:
                if hold_limit < n:
                    exit_idx = hold_limit
                else:
                    exit_idx = n - 1

            if exit_idx is not None and 0 <= exit_idx < n:
                exits[exit_idx] = True
                i = exit_idx + 1
            else:
                i = n

            in_position = False
        else:
            i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s