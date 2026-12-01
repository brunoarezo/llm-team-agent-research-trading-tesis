import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (17, 22, "int"),
    "ancho_horas": (3, 8, "int"),
    "k_desplazamiento": (0.5, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
    "ventana_atr": (24, 72, "int"),
}


def indicators(df, hora_inicio, ancho_horas, k_desplazamiento, hold_bars, ventana_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # ATR por barra, usando únicamente información hasta la barra previa
    atr = tr.rolling(ventana_atr, min_periods=ventana_atr).mean().shift(1)

    bar_return = close - open_
    vol_median = volume.rolling(ventana_atr, min_periods=ventana_atr).median().shift(1)

    # mínimo de las ventana_atr barras previas (sin incluir la actual)
    rolling_min_prev = low.shift(1).rolling(ventana_atr, min_periods=ventana_atr).min()

    hour = df.index.hour
    hora_fin = (hora_inicio + ancho_horas) % 24
    if hora_inicio < hora_fin:
        in_window = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        # ventana que cruza medianoche
        in_window = (hour >= hora_inicio) | (hour < hora_fin)
    in_window = pd.Series(in_window, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["bar_return_atr_units"] = bar_return / atr
    out["volume"] = volume
    out["vol_median"] = vol_median
    out["rolling_min_prev"] = rolling_min_prev
    out["in_window"] = in_window.astype(float)
    out["desplazamiento_threshold"] = k_desplazamiento * atr

    return out


def generate_signals(df, hora_inicio, ancho_horas, k_desplazamiento, hold_bars, ventana_atr):
    ind = indicators(df, hora_inicio, ancho_horas, k_desplazamiento, hold_bars, ventana_atr)

    close = df["close"]
    low = df["low"]

    in_window = ind["in_window"].astype(bool)

    cond_desplazamiento = (-ind["bar_return"]) > (k_desplazamiento * ind["atr"])
    cond_volumen_bajo = ind["volume"] < ind["vol_median"]
    cond_no_ruptura = close > ind["rolling_min_prev"]

    valid = ind["atr"].notna() & ind["vol_median"].notna() & ind["rolling_min_prev"].notna()

    entries = in_window & cond_desplazamiento & cond_volumen_bajo & cond_no_ruptura & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hour = df.index.hour
    hora_fin = (hora_inicio + ancho_horas) % 24
    if hora_inicio < hora_fin:
        window_id = np.where((hour >= hora_inicio) & (hour < hora_fin), 1, 0)
    else:
        window_id = np.where((hour >= hora_inicio) | (hour < hora_fin), 1, 0)

    entry_idx = np.where(entries.values)[0]

    for i in entry_idx:
        entry_price = close.iloc[i]
        recovery_target = entry_price + k_desplazamiento * ind["atr"].iloc[i]

        # fin forzado: fin de la ventana fina (siguiente barra donde in_window pasa a 0)
        # buscamos el final del tramo de ventana que contiene la barra i
        j = i
        while j + 1 < n and window_id[j + 1] == 1:
            j += 1
        forced_exit_idx = min(j + 2, n - 1)

        time_exit_idx = min(i + hold_bars, n - 1)

        exit_idx = None
        limit_idx = min(time_exit_idx, forced_exit_idx)
        for k in range(i + 1, limit_idx + 1):
            if close.iloc[k] >= recovery_target:
                exit_idx = k
                break
        if exit_idx is None:
            exit_idx = limit_idx

        exits.iloc[exit_idx] = True

    return entries, exits