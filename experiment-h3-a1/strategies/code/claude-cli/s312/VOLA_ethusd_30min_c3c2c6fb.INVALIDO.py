import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_exp": (3, 15, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "k_tic": (0.3, 0.9, "float"),
    "k_obj": (0.5, 2.0, "float"),
    "k_stop": (0.8, 2.5, "float"),
}

# Constantes fijas de la idea (no son parámetros libres: no cambian la forma
# de la señal, solo fijan la ventana base de referencia y el horizonte máximo)
N_BASE = 96
HOLD_MAX = 24
ATR_PERIOD = 14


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


def indicators(df, n_exp, k_exp, k_tic, k_obj, k_stop):
    tr = _true_range(df)

    # ATR de referencia de largo plazo (actividad "normal")
    atr_base = tr.rolling(N_BASE, min_periods=N_BASE).mean()

    # ATR de la ventana reciente (posible expansión de rango)
    atr_exp = tr.rolling(n_exp, min_periods=n_exp).mean()

    # ratio de expansión: cuánto más volátil ha sido la ventana reciente
    # frente a la base histórica
    expansion_ratio = atr_exp / atr_base.replace(0, np.nan)

    # retorno acumulado durante la ventana de expansión (signo del movimiento)
    ret_exp = df["close"] / df["close"].shift(n_exp) - 1.0

    # actividad de tics: volumen medio durante la ventana de expansión
    vol_mean_exp = df["volume"].rolling(n_exp, min_periods=n_exp).mean()

    # ratio de agotamiento: volumen de la barra actual frente a la media
    # de volumen de la propia ventana de expansión (todo causal, hasta la
    # barra actual inclusive, sin mirar al futuro)
    tick_ratio = df["volume"] / vol_mean_exp.replace(0, np.nan)

    atr14 = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_base": atr_base,
            "atr_exp": atr_exp,
            "expansion_ratio": expansion_ratio,
            "ret_exp": ret_exp,
            "vol_mean_exp": vol_mean_exp,
            "tick_ratio": tick_ratio,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_exp, k_exp, k_tic, k_obj, k_stop):
    ind = indicators(df, n_exp, k_exp, k_tic, k_obj, k_stop)

    expansion = ind["expansion_ratio"] > k_exp
    downward = ind["ret_exp"] < 0.0
    exhausted = ind["tick_ratio"] < k_tic

    raw_entries = expansion & downward & exhausted
    raw_entries = raw_entries.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr14 = ind["atr14"].values
    raw_entries_arr = raw_entries.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entries_arr[i] and not np.isnan(atr14[i]) and atr14[i] > 0:
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr14[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            hit_target = close[i] >= entry_price + k_obj * entry_atr
            hit_stop = close[i] <= entry_price - k_stop * entry_atr
            hit_time = bars_in_trade >= HOLD_MAX

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    return entries, exits