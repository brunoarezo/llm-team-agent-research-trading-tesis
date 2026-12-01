import pandas as pd
import numpy as np


PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "accum_window": (10, 100, "int"),
    "entry_k": (1.0, 4.0, "float"),
    "exit_k": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, vol_window, accum_window, entry_k, exit_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retornos simples de cada pata (xagusd = A, xauusd = B).
    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    # Volatilidad realizada de cada pata, usada para escalar sus retornos
    # a una escala comparable (evita que la beta natural de la plata
    # domine el spread solo por magnitud).
    vol_a = ret_a.rolling(vol_window).std()
    vol_b = ret_b.rolling(vol_window).std()

    vol_a_safe = vol_a.replace(0.0, np.nan)
    vol_b_safe = vol_b.replace(0.0, np.nan)

    scaled_ret_a = ret_a / vol_a_safe
    scaled_ret_b = ret_b / vol_b_safe

    # Diferencia de retornos escalados: por construcción tiene media
    # aproximadamente cero, sin el nivel a la deriva de la ratio cruda.
    diff = scaled_ret_a - scaled_ret_b

    # Spread acumulado sobre una ventana móvil (estacionario, no un
    # nivel de precio ni una ratio con tendencia de largo plazo).
    spread_accum = diff.rolling(accum_window).sum()

    # Contribución acumulada de cada pata al desplazamiento, para poder
    # atribuir la dislocación a la plata (mayor beta, menor profundidad).
    accum_a = scaled_ret_a.rolling(accum_window).sum()
    accum_b = scaled_ret_b.rolling(accum_window).sum()

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "vol_a": vol_a,
            "vol_b": vol_b,
            "scaled_ret_a": scaled_ret_a,
            "scaled_ret_b": scaled_ret_b,
            "diff": diff,
            "spread_accum": spread_accum,
            "accum_a": accum_a,
            "accum_b": accum_b,
        }
    )
    return out


def generate_signals(df_a, df_b, vol_window, accum_window, entry_k, exit_k, hold_max):
    ind = indicators(df_a, df_b, vol_window, accum_window, entry_k, exit_k, hold_max)

    idx = ind.index
    spread_accum = ind["spread_accum"].values
    accum_a_abs = ind["accum_a"].abs().values
    accum_b_abs = ind["accum_b"].abs().values

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    bars_held = 0

    n = len(idx)
    for i in range(n):
        val = spread_accum[i]
        va = accum_a_abs[i]
        vb = accum_b_abs[i]
        valid = not (np.isnan(val) or np.isnan(va) or np.isnan(vb))

        if position == 0:
            if not valid:
                continue
            # La plata debe dominar el desplazamiento del spread para
            # considerar la dislocación "real" y no ruido del oro.
            silver_driven = va > vb
            if val < -entry_k and silver_driven:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif val > entry_k and silver_driven:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            revert = valid and (-exit_k <= val <= exit_k)
            timeout = bars_held >= hold_max
            if revert or timeout:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            revert = valid and (-exit_k <= val <= exit_k)
            timeout = bars_held >= hold_max
            if revert or timeout:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short