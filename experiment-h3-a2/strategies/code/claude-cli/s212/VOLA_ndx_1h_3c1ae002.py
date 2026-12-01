import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),       # ventana (en barras) para la desviacion tipica de retornos
    "z_shock": (1.0, 4.0, "float"), # multiplo de esa desviacion tipica que define una barra de shock
    "ma_long": (30, 250, "int"),    # media movil de tendencia de fondo
    "hold_max": (2, 20, "int"),     # barras maximas en posicion tras la entrada
    "stop_atr": (0.5, 3.0, "float"),# multiplo de ATR(14) por debajo del minimo de shock para el stop
}


def indicators(df, vol_n, z_shock, ma_long, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno log de la barra actual (usa close_t y close_{t-1}, nada futuro).
    log_return = np.log(close / close.shift(1))

    # Desviacion tipica de los retornos de las vol_n barras terminadas en t-1
    # (se excluye r_t desplazando el resultado un periodo).
    ret_std = log_return.rolling(vol_n).std().shift(1)

    # Shock medido en desviaciones tipicas: unidad homogenea entre regimenes.
    shock_z = log_return / ret_std

    # Filtro estructural de tendencia.
    ma_trend = close.rolling(ma_long).mean()

    # ATR de 14 barras (fijo, tal como especifica la idea) para el stop.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(
        {
            "log_return": log_return,
            "ret_std": ret_std,
            "shock_z": shock_z,
            "ma_trend": ma_trend,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, z_shock, ma_long, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, vol_n, z_shock, ma_long, hold_max, stop_atr)
    log_return = ind["log_return"]
    ret_std = ind["ret_std"]
    ma_trend = ind["ma_trend"]
    atr14 = ind["atr14"]

    # Barra de shock: caida de r_t por debajo de -z_shock desviaciones tipicas.
    is_shock = (log_return < (-z_shock * ret_std)) & ret_std.notna()

    # Filtro de tendencia de fondo, evaluado en la propia barra de shock.
    is_uptrend = close > ma_trend

    # Confirmacion de estabilizacion: la barra siguiente al shock NO perfora
    # su minimo (low_{t+1} >= low_t). Solo usa datos de t y t+1.
    no_new_low = low >= low.shift(1)

    def safe_shift_bool(series, periods):
        return series.shift(periods).fillna(False).astype(bool)

    # Entrada candidata en t+2: shock y tendencia evaluadas en t (shift 2),
    # confirmacion evaluada en t+1 (shift 1). Todo dato usado es anterior
    # al indice de entrada.
    entry_candidate = (
        safe_shift_bool(is_shock, 2)
        & safe_shift_bool(is_uptrend, 2)
        & safe_shift_bool(no_new_low, 1)
    )

    n = len(df)
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()
    candidate_arr = entry_candidate.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_t = -1
    shock_high = np.nan
    stop_level = np.nan

    for t in range(n):
        if not in_position and candidate_arr[t]:
            shock_idx = t - 2
            if shock_idx >= 0 and not np.isnan(atr_arr[shock_idx]):
                entries_arr[t] = True
                in_position = True
                entry_t = t
                shock_high = high_arr[shock_idx]
                stop_level = low_arr[shock_idx] - stop_atr * atr_arr[shock_idx]

        if in_position:
            bars_since_entry = t - entry_t
            if close_arr[t] > shock_high:
                exits_arr[t] = True
                in_position = False
            elif close_arr[t] < stop_level:
                exits_arr[t] = True
                in_position = False
            elif bars_since_entry >= hold_max:
                exits_arr[t] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits