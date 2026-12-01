import numpy as np
import pandas as pd

# --- Constantes estructurales de sesión (no son parámetros libres: definen
# el marco horario de la tesis, no el filtro que se optimiza) ---
# Horas en UTC. Apertura de contado americano ~13:30 ET-adjacent -> se usa
# la barra de las 13:00 como ancla de "inicio de sesión americana".
HORA_APERTURA_US = 13
# Cierre de la sesión de contado americana (~17:00 ET) -> barra de las 21:00.
HORA_CIERRE_US = 21
# Apertura de la sesión europea del día siguiente (~08:00 CET) -> barra 07:00 UTC.
HORA_APERTURA_EU = 7

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_debil": (0.2, 2.0, "float"),
    "pct_vol": (0.3, 0.9, "float"),
    "vol_lookback": (20, 200, "int"),
    "hold_max": (10, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _rolling_percentile_rank(series, window):
    # Percentil causal: posición del valor actual dentro de su propia
    # ventana de `window` barras pasadas (incluida la actual). No usa
    # nada del futuro porque la ventana termina en la barra presente.
    def _rank_last(x):
        return (x <= x[-1]).mean()

    return series.rolling(window, min_periods=window).apply(_rank_last, raw=True)


def indicators(df, atr_n, umbral_debil, pct_vol, vol_lookback, hold_max):
    close = df["close"]

    # ATR causal (media móvil del true range).
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Precio de ancla = cierre de la barra de apertura del contado americano
    # de cada día, propagado hacia adelante (ffill) solo con información
    # pasada dentro del mismo día.
    is_open_us_bar = (df.index.hour == HORA_APERTURA_US) & (df.index.minute == 0)
    anchor_raw = close.where(is_open_us_bar)
    day_key = pd.Series(df.index.date, index=df.index)
    anchor_price = anchor_raw.groupby(day_key).ffill()

    # Recorrido de la sesión americana en curso, en unidades de precio.
    session_diff = close - anchor_price

    # Régimen de volatilidad: ATR relativo al precio y su percentil causal
    # dentro de las últimas `vol_lookback` barras.
    atr_pct = atr / close.replace(0, np.nan)
    atr_pct_rank = _rolling_percentile_rank(atr_pct, vol_lookback)

    # Márgenes continuos (útiles para depurar look-ahead y para el umbral):
    # positivo => condición de cierre débil cumplida.
    weak_close_margin = (-umbral_debil * atr) - session_diff
    # positivo => régimen de volatilidad aceptable (no pánico).
    vol_regime_margin = pct_vol - atr_pct_rank

    out = pd.DataFrame(
        {
            "atr": atr,
            "anchor_price": anchor_price,
            "session_diff": session_diff,
            "atr_pct": atr_pct,
            "atr_pct_rank": atr_pct_rank,
            "weak_close_margin": weak_close_margin,
            "vol_regime_margin": vol_regime_margin,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, umbral_debil, pct_vol, vol_lookback, hold_max):
    ind = indicators(df, atr_n, umbral_debil, pct_vol, vol_lookback, hold_max)

    is_close_bar = (df.index.hour == HORA_CIERRE_US) & (df.index.minute == 0)
    is_eu_open_bar = (df.index.hour == HORA_APERTURA_EU) & (df.index.minute == 0)

    weak_close = ind["weak_close_margin"] > 0
    low_vol_regime = ind["vol_regime_margin"] > 0
    valid_data = (
        ind["atr"].notna() & ind["session_diff"].notna() & ind["atr_pct_rank"].notna()
    )

    entry_signal = is_close_bar & weak_close & low_vol_regime & valid_data

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_arr = entry_signal.to_numpy()
    eu_open_arr = np.asarray(is_eu_open_bar)

    in_position = False
    bars_held = 0
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if eu_open_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits