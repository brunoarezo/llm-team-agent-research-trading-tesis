import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tramo": (2, 8, "int"),
    "n_filtro": (10, 80, "int"),
    "hold_bars": (2, 15, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, n_tramo, n_filtro, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    weekday = df.index.to_series().dt.weekday  # 0=lunes, 4=viernes

    # Retorno del tramo final del viernes: close actual vs close hace n_tramo barras
    tramo_ret = close / close.shift(n_tramo) - 1.0

    # Marca la última barra de cada viernes (siguiente barra cambia de día o de semana)
    day_change = weekday.ne(weekday.shift(-0)) # placeholder, se recalcula abajo con lógica sin futuro
    # Para detectar "última barra del viernes" sin usar información futura,
    # usamos el hecho de que la barra SIGUIENTE es lunes: eso solo se sabe
    # al llegar a esa barra siguiente (lunes), momento en el que miramos hacia atrás.
    is_friday = weekday == 4
    is_monday = weekday == 0

    # Media móvil de filtro (solo pasado)
    sma_filtro = close.rolling(n_filtro, min_periods=n_filtro).mean()

    # ATR de 20 barras (solo pasado)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["tramo_ret"] = tramo_ret
    out["is_friday"] = is_friday
    out["is_monday"] = is_monday
    out["sma_filtro"] = sma_filtro
    out["atr20"] = atr20
    out["weekday"] = weekday
    return out


def generate_signals(df, n_tramo, n_filtro, hold_bars, stop_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_tramo, n_filtro, hold_bars, stop_atr)
    tramo_ret = ind["tramo_ret"]
    is_friday = ind["is_friday"]
    is_monday = ind["is_monday"]
    sma_filtro = ind["sma_filtro"]
    atr20 = ind["atr20"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    tramo_vals = tramo_ret.values
    friday_vals = is_friday.values
    monday_vals = is_monday.values
    sma_vals = sma_filtro.values
    atr_vals = atr20.values

    entry_idx = -1
    stop_level = np.nan

    i = 1
    while i < n:
        # Gestión de salida si hay posición abierta
        if entry_idx != -1:
            bars_held = i - entry_idx
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                entry_idx = -1
                stop_level = np.nan
        else:
            # Condición de entrada: barra anterior es la última del viernes
            # (barra anterior fue viernes y esta barra es lunes -> barra 1 del lunes es i+1 relativa)
            # Aquí interpretamos: barra i-1 = última del viernes, barra i = primera del lunes (índice 0),
            # entramos en la barra i (índice 1 del lunes) -> necesitamos que weekday[i-1] sea viernes,
            # weekday[i] sea lunes (apertura) y weekday en i también lunes para la barra de entrada real.
            if i >= 1 and friday_vals[i - 1] and monday_vals[i]:
                # i es la primera barra del lunes (índice 0). La entrada real es en índice 1 del lunes,
                # es decir la barra i+1, si existe y sigue siendo lunes.
                if i + 1 < n and monday_vals[i + 1]:
                    entry_bar = i + 1
                    ret_ok = not np.isnan(tramo_vals[i - 1]) and tramo_vals[i - 1] < 0.0
                    filt_ok = (not np.isnan(sma_vals[entry_bar])) and close_vals[entry_bar] > sma_vals[entry_bar]
                    atr_ok = not np.isnan(atr_vals[entry_bar])
                    if ret_ok and filt_ok and atr_ok:
                        entries.iloc[entry_bar] = True
                        entry_idx = entry_bar
                        stop_level = close_vals[entry_bar] - stop_atr * atr_vals[entry_bar]
        i += 1

    return entries, exits