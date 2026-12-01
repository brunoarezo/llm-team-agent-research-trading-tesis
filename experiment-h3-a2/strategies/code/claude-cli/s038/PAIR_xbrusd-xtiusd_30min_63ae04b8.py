import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ret": (2, 20, "int"),        # barras para el retorno log acumulado de cada pata
    "n_std": (20, 200, "int"),      # ventana para la desviacion estandar de d (banda)
    "k": (1.0, 4.0, "float"),       # anchura de la banda en desviaciones estandar
    "vol_min": (0.5, 2.5, "float"), # multiplo de la mediana de vol de 500 barras exigido para operar
    "hold_bars": (5, 60, "int"),    # barras maximas en posicion antes de forzar salida
}


def _core(df_a, df_b, n_ret, n_std, vol_min):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # retorno log acumulado en las ultimas n_ret barras de cada pata (sin usar futuro)
    ret_a_cum = log_a - log_a.shift(n_ret)
    ret_b_cum = log_b - log_b.shift(n_ret)

    # d = dislocacion relativa de flujo entre patas
    d = (ret_a_cum - ret_b_cum).reindex(close_a.index)

    # volatilidad realizada conjunta del spread de flujo, sobre n_std barras (trailing)
    std_d = d.rolling(n_std, min_periods=n_std).std()

    # mediana movil de esa volatilidad sobre 500 barras (trailing, sin leak)
    med_period = min(500, n_std * 5)
    vol_median = std_d.rolling(med_period, min_periods=max(n_std, 30)).median()

    vol_ok = std_d > (vol_min * vol_median)

    upper_band = k_placeholder = None  # placeholder para mantener orden de columnas mas abajo
    return d, std_d, vol_median, vol_ok, ret_a_cum, ret_b_cum


def indicators(df_a, df_b, n_ret, n_std, k, vol_min, hold_bars):
    d, std_d, vol_median, vol_ok, ret_a_cum, ret_b_cum = _core(df_a, df_b, n_ret, n_std, vol_min)

    upper_band = k * std_d
    lower_band = -k * std_d

    out = pd.DataFrame(
        {
            "ret_a_cum": ret_a_cum,
            "ret_b_cum": ret_b_cum,
            "d": d,
            "std_d": std_d,
            "vol_median": vol_median,
            "vol_ok": vol_ok.astype(float),
            "upper_band": upper_band,
            "lower_band": lower_band,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_ret, n_std, k, vol_min, hold_bars):
    d, std_d, vol_median, vol_ok, ret_a_cum, ret_b_cum = _core(df_a, df_b, n_ret, n_std, vol_min)

    upper_band = k * std_d
    lower_band = -k * std_d

    valid = d.notna() & std_d.notna() & vol_median.notna()

    raw_long_entry = valid & vol_ok & (d < lower_band)
    raw_short_entry = valid & vol_ok & (d > upper_band)

    idx = d.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    d_vals = d.to_numpy()
    raw_long_vals = raw_long_entry.to_numpy()
    raw_short_vals = raw_short_entry.to_numpy()

    position = 0  # 0 flat, 1 largo del spread, -1 corto del spread
    bars_in_pos = 0

    for i in range(n):
        di = d_vals[i]
        has_d = not np.isnan(di)

        if position == 0:
            if raw_long_vals[i]:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            cross_zero = has_d and di >= 0.0
            if cross_zero or bars_in_pos >= hold_bars:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            cross_zero = has_d and di <= 0.0
            if cross_zero or bars_in_pos >= hold_bars:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto