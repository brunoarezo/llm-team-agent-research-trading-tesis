import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: provisión de liquidez en el vacío de rollover del oro
# Compra caídas anómalas de xauusd en 30min cuando el volumen de tics de la
# barra está por debajo de su propio percentil histórico para esa misma hora
# del día (proxy de libro fino / baja actividad del market maker), la barra
# cae más de lo que justifica la volatilidad reciente y el cierre marca un
# mínimo local. Solo largo.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),    # nº de ocurrencias pasadas de esa misma hora del día usadas para el cuantil de volumen
    "q_vol": (0.05, 0.45, "float"),     # cuantil de volumen por debajo del cual se considera "libro fino"
    "atr_n": (7, 30, "int"),            # periodo del ATR usado como referencia de volatilidad reciente
    "k": (0.5, 3.0, "float"),           # múltiplo del ATR/2 que define una caída "anómala"
    "hold_max": (4, 40, "int"),         # nº máximo de barras que se mantiene la posición
}

_LOWEST_N = 8  # ventana fija: el cierre debe ser el mínimo de las últimas 8 barras


def indicators(df, vol_lookback, q_vol, atr_n, k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # retorno de cierre a cierre en unidades de precio, comparable con el ATR
    bar_ret = close - prev_close

    # umbral de volumen: cuantil q_vol calculado únicamente con ocurrencias
    # PASADAS de esa misma hora del día (shift(1) dentro de cada grupo, para
    # que la barra actual nunca entre en su propio cuantil)
    time_of_day = pd.Index(df.index).time
    min_periods = max(5, vol_lookback // 3)

    def _past_quantile(s):
        return s.shift(1).rolling(vol_lookback, min_periods=min_periods).quantile(q_vol)

    vol_threshold = volume.groupby(time_of_day).transform(_past_quantile)

    rolling_min_close = close.rolling(_LOWEST_N, min_periods=_LOWEST_N).min()
    ret_threshold = -k * atr / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_ret"] = bar_ret
    out["ret_threshold"] = ret_threshold
    out["volume"] = volume
    out["vol_threshold"] = vol_threshold
    out["rolling_min_close"] = rolling_min_close
    return out


def generate_signals(df, vol_lookback, q_vol, atr_n, k, hold_max):
    ind = indicators(df, vol_lookback, q_vol, atr_n, k, hold_max)

    cond_vol = df["volume"] < ind["vol_threshold"]
    cond_ret = ind["bar_ret"] < ind["ret_threshold"]
    cond_low = df["close"] <= ind["rolling_min_close"]

    raw_entry = (cond_vol & cond_ret & cond_low).fillna(False)

    # la condición se evalúa sobre la barra cerrada; la entrada se materializa
    # en la barra siguiente
    raw_entry_shifted = raw_entry.shift(1).fillna(False).to_numpy()

    close_vals = df["close"].to_numpy()
    high_vals = df["high"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > entry_high or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
        else:
            if raw_entry_shifted[i]:
                entries[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits