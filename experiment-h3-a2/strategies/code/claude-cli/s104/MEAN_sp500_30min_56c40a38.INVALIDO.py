import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "push_k": (0.5, 3.0, "float"),
    "trend_ma": (20, 200, "int"),
    "hold_max": (5, 30, "int"),
    "stop_mult": (1.0, 4.0, "float"),
}

# Periodo del ATR de la señal de stop: fijo, no es un parámetro libre optimizable
# (no cambia el tipo de comportamiento de la estrategia, solo su suavizado).
_ATR_N = 14


def _session_close_mask(df):
    # Barra de 30min que cubre 20:30-21:00 UTC: la última barra antes del
    # cierre de la sesión americana (asumiendo timestamps de inicio de barra
    # en UTC, tal como llegan los datos de sp500 en 30min).
    idx = df.index
    return (idx.hour == 20) & (idx.minute == 30)


def _session_returns(df, is_close, vol_n):
    close = df["close"]
    n = len(df)

    prev_sc_full = pd.Series(np.nan, index=df.index)
    ret_dia_full = pd.Series(np.nan, index=df.index)
    sigma_full = pd.Series(np.nan, index=df.index)

    close_idx = df.index[is_close]
    if len(close_idx) == 0:
        return prev_sc_full, ret_dia_full, sigma_full

    session_close_vals = close.loc[close_idx]
    # Cierre de la sesion ANTERIOR (solo pasado, ningun shift negativo)
    prev_session_close = session_close_vals.shift(1)
    # Retorno de la sesion actual respecto de la sesion anterior
    session_ret = session_close_vals / prev_session_close - 1.0
    # Volatilidad reciente: desviacion tipica de las `vol_n` sesiones previas,
    # excluyendo el propio retorno de hoy (shift(1) evita que el shock del
    # dia se autonormalice).
    session_sigma = session_ret.shift(1).rolling(vol_n, min_periods=vol_n).std()

    prev_sc_full.loc[close_idx] = prev_session_close.values
    ret_dia_full.loc[close_idx] = session_ret.values
    sigma_full.loc[close_idx] = session_sigma.values

    return prev_sc_full, ret_dia_full, sigma_full


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, vol_n, push_k, trend_ma, hold_max, stop_mult):
    is_close = _session_close_mask(df)
    prev_sc, ret_dia, sigma_d = _session_returns(df, is_close, vol_n)

    trend_sma = df["close"].rolling(trend_ma, min_periods=trend_ma).mean()
    atr = _atr(df, _ATR_N)

    push_threshold = -push_k * sigma_d
    stop_level_hyp = df["close"] - stop_mult * atr  # nivel de stop ilustrativo, informativo

    out = pd.DataFrame(index=df.index)
    out["is_session_close"] = is_close.astype(float)
    out["ret_dia"] = ret_dia
    out["sigma_d"] = sigma_d
    out["push_threshold"] = push_threshold
    out["prev_session_close"] = prev_sc
    out["trend_sma"] = trend_sma
    out["atr"] = atr
    out["stop_level_hyp"] = stop_level_hyp
    # se exponen tambien para dejar constancia de que forman parte del contrato
    out["hold_max_param"] = float(hold_max)
    out["stop_mult_param"] = float(stop_mult)
    return out


def generate_signals(df, vol_n, push_k, trend_ma, hold_max, stop_mult):
    n = len(df)
    close = df["close"].values

    is_close = _session_close_mask(df)
    prev_sc, ret_dia, sigma_d = _session_returns(df, is_close, vol_n)
    trend_sma = df["close"].rolling(trend_ma, min_periods=trend_ma).mean()
    atr = _atr(df, _ATR_N)

    # Condicion de desplazamiento excesivo a la baja (flujo mecanico de cierre)
    push_cond = ret_dia < (-push_k * sigma_d)
    # Filtro de estructura: solo se compra la sobrerreaccion mientras la
    # deriva primaria del indice sigue intacta
    trend_cond = df["close"] > trend_sma

    entry_signal = (is_close & push_cond & trend_cond).fillna(False).to_numpy()
    prev_sc_arr = prev_sc.to_numpy()
    atr_arr = atr.to_numpy()
    close_arr = close

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_idx = -1
    ref_level = np.nan
    stop_level = np.nan

    for i in range(n):
        if position_open:
            bars_held = i - entry_idx
            exit_now = False

            # (b) objetivo: recuperacion del nivel de referencia
            if not math.isnan(ref_level) and close_arr[i] > ref_level:
                exit_now = True
            # (c) stop por volatilidad
            elif not math.isnan(stop_level) and close_arr[i] < stop_level:
                exit_now = True
            # (a) horizonte maximo de tenencia
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                position_open = False
                entry_idx = -1
                ref_level = np.nan
                stop_level = np.nan
        else:
            if entry_signal[i] and not math.isnan(prev_sc_arr[i]) and not math.isnan(atr_arr[i]):
                entries[i] = True
                position_open = True
                entry_idx = i
                ref_level = prev_sc_arr[i]
                stop_level = close_arr[i] - stop_mult * atr_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits