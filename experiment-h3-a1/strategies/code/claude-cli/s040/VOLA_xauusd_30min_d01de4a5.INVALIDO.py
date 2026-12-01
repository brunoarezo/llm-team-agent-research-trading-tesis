import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),        # ventana para ATR y volumen medio de referencia
    "k_atr": (1.0, 4.0, "float"),   # múltiplo de ATR que define "vela de rango extremo"
    "k_vol": (1.1, 3.5, "float"),   # múltiplo del volumen medio que define "pico de tics"
    "hold_bars": (3, 24, "int"),    # barras máximas en la operación antes de salir por tiempo
    "stop_atr": (0.5, 3.0, "float"),# múltiplo de ATR bajo el mínimo de la vela de choque para el stop
}

# Constantes fijas de la tesis (no son parámetros libres: no escalan la señal,
# fijan el contexto estructural y horario descrito en la idea).
_N_ESTR = 20        # barras previas usadas para el mínimo estructural de referencia
_MARGIN_ATR = 1.0   # margen (en ATR) tolerado por debajo del mínimo estructural
_HORA_INI = 0       # inicio ventana de baja liquidez (sesión asiática, hora del índice)
_HORA_FIN = 8        # fin ventana de baja liquidez (antes del solape Londres-NY)


def indicators(df, n_atr, k_atr, k_vol, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero y ATR calculado SOLO con barras pasadas (shift(1) excluye
    # la barra actual del promedio, evitando que la propia vela de choque
    # infle su propio umbral).
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    # Volumen de tics medio de referencia, también solo con barras pasadas.
    vol_avg = volume.rolling(n_atr, min_periods=n_atr).mean().shift(1)
    vol_ratio = volume / vol_avg

    # Posición del cierre dentro del rango de la barra: 0 = cierre en el
    # mínimo, 1 = cierre en el máximo.
    bar_range = (high - low).replace(0.0, np.nan)
    range_pos = (close - low) / bar_range

    bar_ret = close - open_

    # Mínimo estructural de las n_estr barras PREVIAS (no incluye la barra
    # actual) para el filtro de no-ruptura.
    struct_min = low.shift(1).rolling(_N_ESTR, min_periods=_N_ESTR).min()

    hour = pd.Series(df.index.hour, index=df.index, dtype=float)

    shock_score = tr / atr

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "vol_ratio": vol_ratio,
            "range_pos": range_pos,
            "bar_ret": bar_ret,
            "struct_min": struct_min,
            "hour": hour,
            "shock_score": shock_score,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_atr, k_vol, hold_bars, stop_atr):
    ind = indicators(df, n_atr, k_atr, k_vol, hold_bars, stop_atr)

    in_liquidity_gap = (ind["hour"] >= _HORA_INI) & (ind["hour"] < _HORA_FIN)

    no_break = df["close"] >= (ind["struct_min"] - _MARGIN_ATR * ind["atr"])

    shock_cond = (
        (ind["shock_score"] > k_atr)
        & (ind["range_pos"] <= (1.0 / 3.0))
        & (ind["bar_ret"] < 0)
        & (ind["vol_ratio"] > k_vol)
        & in_liquidity_gap
        & no_break
    )
    shock_cond = shock_cond.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    shock_arr = shock_cond.to_numpy()
    close_arr = df["close"].to_numpy(dtype=float)
    high_arr = df["high"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    atr_arr = ind["atr"].to_numpy(dtype=float)

    in_position = False
    entry_idx = -1
    shock_mid = np.nan
    shock_low = np.nan
    stop_level = -np.inf

    for i in range(1, n):
        if not in_position:
            # La vela de choque cerró en i-1 (todas las condiciones evaluadas
            # con datos hasta esa barra); se entra en la apertura de i.
            if shock_arr[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
                shock_mid = (high_arr[i - 1] + low_arr[i - 1]) / 2.0
                shock_low = low_arr[i - 1]
                shock_atr = atr_arr[i - 1]
                stop_level = (
                    shock_low - stop_atr * shock_atr
                    if not np.isnan(shock_atr)
                    else -np.inf
                )
        else:
            bars_since = i - entry_idx
            reached_mid = close_arr[i] > shock_mid
            timed_out = bars_since >= hold_bars
            stopped_out = close_arr[i] < stop_level

            if reached_mid or timed_out or stopped_out:
                exits[i] = True
                in_position = False
                entry_idx = -1
                shock_mid = np.nan
                shock_low = np.nan
                stop_level = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s