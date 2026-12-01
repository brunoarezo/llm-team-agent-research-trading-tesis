import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 40, "int"),
    "k_sigma": (0.5, 2.5, "float"),
    "trend_n": (10, 100, "int"),
    "hold_bars": (1, 6, "int"),
    "stop_k": (0.5, 3.0, "float"),
}


def _session_features(df, vol_n, trend_n):
    """Calcula, de forma causal, la estructura de sesión (Tokio) y los
    indicadores continuos que necesitan tanto indicators() como
    generate_signals(). No usa ningún dato de precio/volumen futuro:
    solo se apoya en el índice de tiempo (calendario, conocido de
    antemano) y en ventanas retrospectivas (rolling / ffill / shift
    positivo)."""
    idx = df.index
    day_key = idx.normalize()
    t = pd.Series(idx, index=idx)

    bar_num = t.groupby(day_key).cumcount()
    session_size = t.groupby(day_key).transform("size")

    is_first = bar_num == 0
    is_second = bar_num == 1
    is_last = bar_num == (session_size - 1)

    # retorno log open->close de la barra de apertura de cada sesion
    open_ret = np.log(df["close"] / df["open"])

    # propaga (solo hacia adelante, dentro del mismo dia) el valor
    # observado en la primera barra al resto de barras de la sesion
    session_open_ret = open_ret.where(is_first).groupby(day_key).ffill()
    session_open_close = df["close"].where(is_first).groupby(day_key).ffill()
    session_open_low = df["low"].where(is_first).groupby(day_key).ffill()

    # una observacion de "drop" por sesion (indexada por la fecha del dia)
    daily_drop = open_ret[is_first]
    daily_drop = pd.Series(daily_drop.values, index=day_key[is_first.values])
    min_p = max(3, vol_n // 2)
    # shift(1): la sigma de hoy se calcula solo con sesiones PREVIAS
    daily_sigma = (
        daily_drop.abs().rolling(vol_n, min_periods=min_p).median().shift(1)
    )

    day_key_series = pd.Series(day_key, index=idx)
    sigma = day_key_series.map(daily_sigma)
    sigma.index = idx

    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    session_sma_at_open = sma_trend.where(is_first).groupby(day_key).ffill()

    out = pd.DataFrame(index=idx)
    out["bar_num_in_session"] = bar_num
    out["is_first_bar_of_session"] = is_first
    out["is_second_bar_of_session"] = is_second
    out["is_last_bar_of_session"] = is_last
    out["session_open_ret"] = session_open_ret
    out["sigma"] = sigma
    out["session_open_close"] = session_open_close
    out["session_open_low"] = session_open_low
    out["sma_trend"] = sma_trend
    out["session_sma_at_open"] = session_sma_at_open
    out["trend_ok"] = session_open_close > session_sma_at_open
    return out


def indicators(df, vol_n, k_sigma, trend_n, hold_bars, stop_k):
    feat = _session_features(df, vol_n, trend_n)

    result = pd.DataFrame(index=df.index)
    result["session_open_ret"] = feat["session_open_ret"]
    result["sigma"] = feat["sigma"]
    result["entry_threshold"] = -k_sigma * feat["sigma"]
    result["sma_trend"] = feat["sma_trend"]
    result["session_open_close"] = feat["session_open_close"]
    result["trend_ok"] = feat["trend_ok"].astype(float)
    result["stop_level"] = feat["session_open_low"] - stop_k * feat["sigma"]
    result["bar_num_in_session"] = feat["bar_num_in_session"]
    # hold_bars no genera un indicador continuo propio (es un conteo de
    # barras), se deja visible para inspeccion/depuracion del contrato
    result["hold_bars_param"] = float(hold_bars)
    return result


def generate_signals(df, vol_n, k_sigma, trend_n, hold_bars, stop_k):
    feat = _session_features(df, vol_n, trend_n)

    raw_entries = (
        feat["is_second_bar_of_session"]
        & feat["sigma"].notna()
        & (feat["session_open_ret"] < (-k_sigma * feat["sigma"]))
        & feat["trend_ok"]
    )

    stop_level = feat["session_open_low"] - stop_k * feat["sigma"]

    n = len(df)
    entries_arr = raw_entries.to_numpy()
    low_arr = df["low"].to_numpy()
    stop_arr = stop_level.to_numpy()
    is_last_arr = feat["is_last_bar_of_session"].to_numpy()

    entries_final = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    current_stop = -np.inf

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = low_arr[i] < current_stop
            hit_time = bars_in_trade >= hold_bars
            hit_session_end = bool(is_last_arr[i])
            if hit_stop or hit_time or hit_session_end:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                current_stop = -np.inf

        if (not in_position) and entries_arr[i] and not np.isnan(stop_arr[i]):
            entries_final[i] = True
            in_position = True
            bars_in_trade = 0
            current_stop = stop_arr[i]

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits