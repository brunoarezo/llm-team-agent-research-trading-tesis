import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 45, "int"),
    "m": (8, 25, "int"),
    "k_entry": (0.2, 0.8, "float"),
    "k_exit": (0.4, 1.0, "float"),
}

_REJECT_FRAC = 0.333  # tercio inferior del rango de la barra


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n, m, k_entry, k_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    rng = (high - low)

    # Barra de rechazo profundo: cierre en el tercio inferior de su propio rango.
    rechazo = close < (low + _REJECT_FRAC * rng)
    rechazo = rechazo.fillna(False)

    # high de la barra solo cuenta si hubo rechazo, si no NaN para no entrar en el maximo
    high_rechazo = high.where(rechazo)

    # nivel_r: maximo de los high de barras de rechazo entre las n barras YA CERRADAS
    # anteriores a la barra de decision. shift(1) excluye la propia barra de decision.
    nivel_r = high_rechazo.shift(1).rolling(window=n, min_periods=1).max()

    # ATR60: ventana fija de 60 barras, rezagada una barra, independiente de n y m.
    tr = _true_range(df)
    atr60 = tr.shift(1).rolling(window=60, min_periods=60).mean()

    hour = df.index.hour
    hora_valida = pd.Series(hour, index=df.index).isin([8, 12, 16, 20])

    umbral_entrada = nivel_r + k_entry * atr60
    cierre_supera = close > umbral_entrada

    out = pd.DataFrame(index=df.index)
    out["rechazo"] = rechazo
    out["nivel_r"] = nivel_r
    out["atr60"] = atr60
    out["umbral_entrada"] = umbral_entrada
    out["cierre_supera"] = cierre_supera
    out["hora_valida"] = hora_valida
    return out


def generate_signals(df, n, m, k_entry, k_exit):
    ind = indicators(df, n, m, k_entry, k_exit)
    close = df["close"]
    nivel_r = ind["nivel_r"]
    atr60 = ind["atr60"]
    cierre_supera = ind["cierre_supera"].fillna(False)
    hora_valida = ind["hora_valida"]

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hour = df.index.hour.to_numpy()

    cierre_supera_np = cierre_supera.to_numpy()
    hora_valida_np = hora_valida.to_numpy()
    nivel_r_np = nivel_r.to_numpy()
    atr60_np = atr60.to_numpy()
    close_np = close.to_numpy()

    hold_bars = max(8, min(18, round(0.5 * n)))

    # Historial de condicion (2) cumplida, para chequear dormancia de m barras.
    cond2_history = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1
    nivel_e = np.nan

    entries_np = np.zeros(n_bars, dtype=bool)
    exits_np = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        # Registrar si esta barra cumple la condicion (2) de ruptura bruta,
        # independientemente de si se puede operar (sirve para la dormancia).
        if not np.isnan(nivel_r_np[i]) and not np.isnan(atr60_np[i]) and cierre_supera_np[i]:
            cond2_history[i] = True

        if in_position:
            bars_since_entry = i - entry_idx
            can_trade = hour[i] != 0  # barra operable para salida: hora distinta de 0
            cond_a = False
            if not np.isnan(nivel_e) and not np.isnan(atr60_np[i]):
                cond_a = close_np[i] < (nivel_e - k_exit * atr60_np[i])
            cond_b = bars_since_entry >= hold_bars
            if can_trade and (cond_a or cond_b):
                exits_np[i] = True
                in_position = False
                entry_idx = -1
                nivel_e = np.nan
            continue

        # Buscar entrada
        if hora_valida_np[i] and cond2_history[i]:
            # dormancia: ninguna de las m barras anteriores cumplio (2)
            lo = max(0, i - m)
            if not cond_history_any(cond2_history, lo, i):
                entries_np[i] = True
                in_position = True
                entry_idx = i
                nivel_e = nivel_r_np[i]

    entries = pd.Series(entries_np, index=df.index)
    exits = pd.Series(exits_np, index=df.index)
    return entries, exits


def cond_history_any(arr, lo, hi):
    # True si alguna barra en [lo, hi) cumplio la condicion (excluye la propia barra hi)
    if hi <= lo:
        return False
    return bool(arr[lo:hi].any())