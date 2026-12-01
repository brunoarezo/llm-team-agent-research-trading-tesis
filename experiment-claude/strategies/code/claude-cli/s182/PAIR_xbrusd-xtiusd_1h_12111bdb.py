import pandas as pd
import numpy as np


PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "k": (2, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, k, hold_max):
    idx = df_a.index

    close_a = df_a["close"]
    high_a = df_a["high"]
    low_a = df_a["low"]

    close_b = df_b["close"].reindex(idx)
    high_b = df_b["high"].reindex(idx)
    low_b = df_b["low"].reindex(idx)

    prev_close_a = close_a.shift(1)
    prev_close_b = close_b.shift(1)

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    # Retorno logarítmico acumulado de cada pata en las últimas k barras
    cumret_a = log_ret_a.rolling(window=k, min_periods=k).sum()
    cumret_b = log_ret_b.rolling(window=k, min_periods=k).sum()

    # Divergencia de retornos: xtiusd (B) menos xbrusd (A)
    diff_ret = cumret_b - cumret_a

    std_diff = diff_ret.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    std_diff_safe = std_diff.replace(0.0, np.nan)

    z_score = diff_ret / std_diff_safe

    # Rango verdadero de cada pata, para filtrar horas muertas
    tr_a = pd.concat(
        [
            (high_a - low_a),
            (high_a - prev_close_a).abs(),
            (low_a - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_b = pd.concat(
        [
            (high_b - low_b),
            (high_b - prev_close_b).abs(),
            (low_b - prev_close_b).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_a_median = tr_a.rolling(window=ventana, min_periods=ventana).median()
    tr_b_median = tr_b.rolling(window=ventana, min_periods=ventana).median()

    activity_filter = (tr_a > tr_a_median) & (tr_b > tr_b_median)

    out = pd.DataFrame(index=idx)
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["diff_ret"] = diff_ret
    out["std_diff"] = std_diff
    out["z_score"] = z_score
    out["tr_a"] = tr_a
    out["tr_b"] = tr_b
    out["tr_a_median"] = tr_a_median
    out["tr_b_median"] = tr_b_median
    out["activity_filter"] = activity_filter
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, k, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, k, hold_max)
    idx = df_a.index
    n = len(idx)

    z = ind["z_score"]
    diff_ret = ind["diff_ret"]
    activity = ind["activity_filter"]

    raw_long = (z < -umbral_z) & activity & z.notna()
    raw_short = (z > umbral_z) & activity & z.notna()

    # Se leen como arrays de solo lectura; nunca se escribe sobre ellos.
    diff_vals = diff_ret.to_numpy()
    raw_long_vals = raw_long.to_numpy()
    raw_short_vals = raw_short.to_numpy()

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        d = diff_vals[i]
        d_valid = not np.isnan(d)

        if position == 1:
            bars_held += 1
            crossed_back = d_valid and d >= 0.0
            timed_out = bars_held >= hold_max
            if crossed_back or timed_out:
                exits_long[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            crossed_back = d_valid and d <= 0.0
            timed_out = bars_held >= hold_max
            if crossed_back or timed_out:
                exits_short[i] = True
                position = 0
                bars_held = 0

        if position == 0:
            if raw_long_vals[i]:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif raw_short_vals[i]:
                entries_short[i] = True
                position = -1
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx, dtype=bool)
    salidas_largo = pd.Series(exits_long, index=idx, dtype=bool)
    entradas_corto = pd.Series(entries_short, index=idx, dtype=bool)
    salidas_corto = pd.Series(exits_short, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto