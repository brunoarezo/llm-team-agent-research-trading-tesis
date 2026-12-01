import pandas as pd
import numpy as np

# Barra de referencia del fixing de cierre de Xetra: la barra de 30min que
# CIERRA a las 16:00 GMT en horario de invierno (abre a las 15:30 GMT).
# Es un hecho institucional fijo (hora real de la subasta), no un parámetro
# libre de optimización.
FIXING_BAR_HOUR = 15
FIXING_BAR_MINUTE = 30

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "mult_rango": (1.0, 4.0, "float"),
    "hold_bars": (2, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, n_atr, k_atr, mult_rango, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True range / ATR clásico, causal: usa high/low de la barra actual
    # (ya cerrada) y el cierre de la barra anterior.
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Desplazamiento de precio de la propia barra (cierre vs cierre previo),
    # en unidades de precio, causal.
    price_move = close - prev_close

    # Rango intrabarra: mide si el movimiento fue "inventario" (rango
    # contenido) o "información" (rango que revienta el ATR).
    rango = high - low

    # Máximo de referencia previo al fixing: máximo de las `hold_bars`
    # barras anteriores a la barra actual, excluyendo la barra actual
    # (shift(1) antes del rolling). Solo mira hacia atrás.
    ref_max = high.shift(1).rolling(window=hold_bars, min_periods=1).max()

    out = pd.DataFrame(
        {
            "atr": atr,
            "price_move": price_move,
            "rango": rango,
            "ref_max": ref_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_atr, mult_rango, hold_bars, stop_atr):
    ind = indicators(df, n_atr, k_atr, mult_rango, hold_bars, stop_atr)
    atr = ind["atr"]
    price_move = ind["price_move"]
    rango = ind["rango"]
    ref_max = ind["ref_max"]

    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        is_fixing_bar = (idx.hour == FIXING_BAR_HOUR) & (idx.minute == FIXING_BAR_MINUTE)
    else:
        is_fixing_bar = np.zeros(len(df), dtype=bool)
    is_fixing_bar = pd.Series(is_fixing_bar, index=df.index)

    # (1) desplazamiento bajista desproporcionado frente al ATR
    condicion_bajista = (-price_move) > (k_atr * atr)
    # (2) rango contenido: la subasta desplazó precio sin "reventar" el
    # rango de la barra -> huella de flujo forzado, no de noticia.
    condicion_rango = rango <= (mult_rango * atr)

    fixing_signal = (
        is_fixing_bar
        & condicion_bajista
        & condicion_rango
        & atr.notna()
        & ref_max.notna()
    )

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    fixing_arr = fixing_signal.to_numpy()
    atr_vals = atr.to_numpy()
    ref_max_vals = ref_max.to_numpy()
    open_vals = df["open"].to_numpy()
    high_vals = df["high"].to_numpy()
    low_vals = df["low"].to_numpy()

    trade_end_idx = -1  # última barra ocupada por una operación abierta

    for t in range(n - 1):
        if t <= trade_end_idx:
            continue  # ya hay una operación abierta, no se apila otra
        if not fixing_arr[t]:
            continue

        entry_idx = t + 1
        if entry_idx >= n:
            continue

        entry_price = open_vals[entry_idx]
        stop_level = entry_price - stop_atr * atr_vals[t]
        target_level = ref_max_vals[t]

        exit_idx_limite = min(entry_idx + hold_bars, n - 1)
        chosen_exit = exit_idx_limite

        for j in range(entry_idx, exit_idx_limite + 1):
            if low_vals[j] <= stop_level:
                chosen_exit = j
                break
            if high_vals[j] >= target_level:
                chosen_exit = j
                break

        entries_arr[entry_idx] = True
        exits_arr[chosen_exit] = True
        trade_end_idx = chosen_exit

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits