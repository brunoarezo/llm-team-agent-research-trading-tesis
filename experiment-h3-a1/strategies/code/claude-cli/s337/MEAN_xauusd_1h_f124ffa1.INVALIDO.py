import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Prima de cobertura de riesgo de evento en XAUUSD:
# compra de la caida del oro en el tramo de aversion sin confirmacion de tendencia
# ---------------------------------------------------------------------------
#
# Constantes fijas del mecanismo (no son parametros libres porque no cambian
# la forma de la senal, solo fijan la definicion operativa de "tendencia" y
# "sesion liquida"):
#   PEND_LB      -> barras atras para medir la pendiente de la SMA larga
#   VOL_MULT     -> multiplicador de volumen sobre la mediana de 250 barras
#   HOLD_MAX     -> maximo de barras en posicion
#   SESSION_HOURS-> horas UTC del solape Europa/America

PEND_LB = 20
VOL_MULT = 1.5
HOLD_MAX = 48
SESSION_HOURS = (12, 15)  # inclusive, solape Londres-Nueva York aprox.
STD_LOOKBACK = 250
VOL_LOOKBACK = 250
ATR_PERIOD = 14

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "ma_corto": (5, 30, "int"),
    "n_caida": (2, 12, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, ma_largo, ma_corto, n_caida, k_sigma, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()
    sma_corto = close.rolling(ma_corto, min_periods=ma_corto).mean()
    sma_largo_pend = sma_largo - sma_largo.shift(PEND_LB)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    # retorno de las ultimas n_caida barras cerradas
    ret_n = close.pct_change(n_caida)
    # volatilidad propia de ese retorno, medida sobre las ultimas 250 barras
    std_ret_n = ret_n.rolling(STD_LOOKBACK, min_periods=50).std()

    # actividad (volumen de tics) acumulada en la caida, vs su mediana historica
    vol_sum_n = volume.rolling(n_caida, min_periods=n_caida).sum()
    vol_median_n = vol_sum_n.rolling(VOL_LOOKBACK, min_periods=50).median()

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["sma_largo_pend"] = sma_largo_pend
    out["atr14"] = atr14
    out["ret_n"] = ret_n
    out["std_ret_n"] = std_ret_n
    out["vol_sum_n"] = vol_sum_n
    out["vol_median_n"] = vol_median_n
    out["drop_threshold"] = -k_sigma * std_ret_n
    return out


def generate_signals(df, ma_largo, ma_corto, n_caida, k_sigma, stop_atr):
    ind = indicators(df, ma_largo, ma_corto, n_caida, k_sigma, stop_atr)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)

    sma_largo = ind["sma_largo"].to_numpy()
    sma_corto = ind["sma_corto"].to_numpy()
    sma_largo_pend = ind["sma_largo_pend"].to_numpy()
    atr14 = ind["atr14"].to_numpy()
    ret_n = ind["ret_n"].to_numpy()
    std_ret_n = ind["std_ret_n"].to_numpy()
    vol_sum_n = ind["vol_sum_n"].to_numpy()
    vol_median_n = ind["vol_median_n"].to_numpy()

    hours = df.index.hour
    session_ok = (hours >= SESSION_HOURS[0]) & (hours <= SESSION_HOURS[1])

    # (a) estructura de fondo intacta: encima de la SMA larga y esta subiendo
    trend_ok = (close > sma_largo) & (sma_largo_pend > 0)
    # (b) caida desproporcionada respecto a la volatilidad propia reciente
    drop_ok = ret_n < (-k_sigma * std_ret_n)
    # (c) expansion de actividad durante la caida
    vol_ok = vol_sum_n > (VOL_MULT * vol_median_n)

    warmed_up = (
        ~np.isnan(sma_largo)
        & ~np.isnan(sma_corto)
        & ~np.isnan(sma_largo_pend)
        & ~np.isnan(atr14)
        & ~np.isnan(std_ret_n)
        & ~np.isnan(vol_median_n)
    )

    candidate = trend_ok & drop_ok & vol_ok & session_ok & warmed_up

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    min_low_since_entry = np.inf

    for i in range(n):
        if in_position:
            if low[i] < min_low_since_entry:
                min_low_since_entry = low[i]
            stop_level = min_low_since_entry - stop_atr * atr14[entry_idx]
            bars_held = i - entry_idx

            exit_now = (
                close[i] > sma_corto[i]           # (1) reversion completada
                or close[i] < sma_largo[i]          # (2) invalidacion de regimen
                or close[i] < stop_level            # (3) stop bajo el minimo desde entrada
                or bars_held >= HOLD_MAX            # (4) tiempo maximo en posicion
            )

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                min_low_since_entry = np.inf
        else:
            if candidate[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                min_low_since_entry = low[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s