import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima de reversion tras impulso bajista de varias barras (AUDJPY, 1H)
#
# Tesis: un derrumbe de varias horas en AUDJPY (el carry trade por excelencia)
# fuerza liquidaciones apalancadas no discrecionales. Eso empuja el precio
# por debajo de su valor de referencia (media movil menos un colchon de ATR)
# y genera una prima de reversion que se cobra solo desde el lado largo.
#
# Entrada (barra t, con datos ya cerrados hasta t):
#   - close[t] < SMA(n_ma)[t] - k_atr * ATR(14)[t]
#   - suma de los retornos de las ultimas n_drop barras (incl. t) < 0
#   - low[t] es el minimo de las ultimas n_low barras (incl. t)
#
# Salida:
#   - close vuelve a superar SMA(n_ma) - 0.5 * ATR(14), o
#   - han pasado hold_max barras desde la entrada
#   (lo que ocurra primero)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_ma": (50, 150, "int"),      # ventana de la media movil de referencia (centro ~100)
    "k_atr": (1.0, 2.6, "float"),  # colchon en ATR para la entrada bajo la media (centro ~1.8)
    "n_drop": (1, 5, "int"),       # barras usadas para confirmar el impulso bajista (centro ~3)
    "n_low": (10, 30, "int"),      # ventana para exigir minimo local (centro ~20)
    "hold_max": (6, 26, "int"),    # barras maximas en posicion (centro ~16)
}

_ATR_PERIOD = 14  # fijo, no es parametro libre: define el ATR de referencia del par


def indicators(df, n_ma, k_atr, n_drop, n_low, hold_max):
    # hold_max no participa en el calculo de indicadores continuos (solo
    # controla la salida por tiempo en generate_signals); se declara para
    # cumplir el contrato de firma identica.
    _ = hold_max

    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    returns = close.pct_change()
    sum_returns = returns.rolling(n_drop, min_periods=n_drop).sum()

    rolling_min_low = low.rolling(n_low, min_periods=n_low).min()

    ma_lower_entry = ma - k_atr * atr
    ma_lower_exit = ma - 0.5 * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "ma": ma,
            "ma_lower_entry": ma_lower_entry,
            "ma_lower_exit": ma_lower_exit,
            "sum_returns": sum_returns,
            "rolling_min_low": rolling_min_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, k_atr, n_drop, n_low, hold_max):
    ind = indicators(df, n_ma, k_atr, n_drop, n_low, hold_max)

    entry_cond = (
        (df["close"] < ind["ma_lower_entry"])
        & (ind["sum_returns"] < 0)
        & (df["low"] <= ind["rolling_min_low"])
    ).fillna(False)

    exit_price_cond = (df["close"] > ind["ma_lower_exit"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_price_cond.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if exit_vals[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits