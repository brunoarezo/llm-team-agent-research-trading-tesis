import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "j": (2, 12, "int"),
    "g": (1.0, 3.5, "float"),
    "r": (2, 16, "int"),
    "c": (0.2, 0.9, "float"),
    "atr_mult": (0.8, 3.0, "float"),
}

_LONDON_FIX_HOUR = 16
_LONDON_FIX_MINUTE = 0


def _is_fix_bar(index):
    # Barra de 15min que contiene el fixing de Londres (16:00 hora de Londres,
    # asumiendo índice ya en hora de Londres). La barra que "contiene" las
    # 16:00 es la que abre a las 16:00 (convención estándar de barras OHLC:
    # timestamp = apertura del intervalo).
    return (index.hour == _LONDON_FIX_HOUR) & (index.minute == _LONDON_FIX_MINUTE)


def indicators(df, j, g, r, c, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las j barras previas (sin incluir la barra actual),
    # calculado en cada barra: close_actual_anterior / close_hace_j_barras - 1
    # evaluado sobre el cierre de la barra previa a la actual (no usa datos futuros).
    prev_close = close.shift(1)
    ret_j = prev_close / close.shift(1 + j) - 1.0

    # Magnitud del arrastre
    drag_mag = ret_j.abs()

    # Mediana móvil de esa magnitud en las últimas 30 sesiones (~26 barras de 15min
    # por sesión de 6.5h aprox; usamos 30 sesiones de 26 barras = 780 barras,
    # calculada solo con datos pasados vía rolling estándar, sin center=True).
    bars_per_session = 26
    window = 30 * bars_per_session
    median_mag = drag_mag.rolling(window=window, min_periods=bars_per_session).median()

    # ATR(20) de 15min, calculado con datos pasados únicamente
    prev_close_atr = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close_atr).abs(),
        (low - prev_close_atr).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    # Marca de barra de fixing (booleana, continua en el sentido de exponerla)
    is_fix = pd.Series(_is_fix_bar(df.index), index=df.index)

    # Ratio de arrastre respecto al umbral (valor continuo útil para depurar)
    ratio_drag = drag_mag / median_mag

    out = pd.DataFrame({
        "ret_j": ret_j,
        "drag_mag": drag_mag,
        "median_mag": median_mag,
        "ratio_drag": ratio_drag,
        "atr20": atr20,
        "is_fix_bar": is_fix.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, j, g, r, c, atr_mult):
    ind = indicators(df, j, g, r, c, atr_mult)

    close = df["close"]
    low = df["low"]
    n = len(df)

    is_fix = ind["is_fix_bar"].astype(bool)
    ret_j = ind["ret_j"]
    drag_mag = ind["drag_mag"]
    median_mag = ind["median_mag"]
    atr20 = ind["atr20"]

    # Condición de disparo evaluada AL CIERRE de la barra de fixing:
    # arrastre negativo (venta de libra) y magnitud > g * mediana histórica.
    trigger = (
        is_fix
        & (ret_j < 0)
        & (drag_mag > g * median_mag)
        & median_mag.notna()
        & atr20.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    trigger_idx = np.flatnonzero(trigger.to_numpy())

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = atr20.to_numpy()
    ret_j_vals = ret_j.to_numpy()

    for ti in trigger_idx:
        entry_i = ti + 1
        if entry_i >= n:
            continue  # no hay barra siguiente para entrar

        entries.iloc[entry_i] = True

        entry_price = close_vals[entry_i]
        # Magnitud absoluta del arrastre previo, en precio, medida desde el
        # cierre previo al fixing hasta el cierre de la barra de fixing.
        # Se usa para definir la "recuperación de una fracción c del arrastre".
        pre_fix_close = close_vals[ti]
        drag_return = ret_j_vals[ti]  # negativo
        drag_price_move = abs(drag_return) * pre_fix_close
        recovery_target = pre_fix_close + c * drag_price_move

        atr_at_entry = atr_vals[ti]
        if np.isnan(atr_at_entry):
            continue
        stop_price = entry_price - atr_mult * atr_at_entry

        # Recorremos hacia adelante desde la barra siguiente a la entrada
        # buscando: stop tocado, recuperación de la fracción c del arrastre,
        # o límite de r barras tras el fixing.
        max_exit_i = min(ti + r, n - 1)
        exit_i = None
        for k in range(entry_i, max_exit_i + 1):
            if low_vals[k] <= stop_price:
                exit_i = k
                break
            if close_vals[k] >= recovery_target:
                exit_i = k
                break
        if exit_i is None:
            exit_i = max_exit_i

        exits.iloc[exit_i] = True

    return entries, exits