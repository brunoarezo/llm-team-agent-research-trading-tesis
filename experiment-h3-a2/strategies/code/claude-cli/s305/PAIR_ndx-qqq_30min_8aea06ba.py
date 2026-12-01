import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _session_context(df_a, df_b, lookback, z_window):
    """Alinea a barras comunes y calcula el z-score del spread de retornos
    junto con la posicion dentro de la sesion regular (marcada por df_b,
    el ETF que solo cotiza en horario regular), sin usar informacion futura.
    """
    common_idx = df_a.index.intersection(df_b.index)

    a_close = df_a.loc[common_idx, "close"]
    b_close = df_b.loc[common_idx, "close"]

    r_a = np.log(a_close / a_close.shift(lookback))
    r_b = np.log(b_close / b_close.shift(lookback))
    d = r_a - r_b

    mean_d = d.rolling(window=z_window, min_periods=z_window).mean()
    std_d = d.rolling(window=z_window, min_periods=z_window).std()
    z = (d - mean_d) / std_d.replace(0.0, np.nan)

    # Clave de dia (usa solo la marca de tiempo de la propia barra: no es
    # informacion futura, es simplemente "que dia es hoy").
    day_key = pd.Series(common_idx.normalize(), index=common_idx)

    # Posicion de la barra dentro del dia (solo depende de barras ya vistas
    # hoy: cumcount nunca mira hacia adelante).
    bars_since_open = day_key.groupby(day_key.values).cumcount()

    # Duracion tipica de la sesion, estimada SOLO con dias anteriores
    # (shift(1) antes de promediar), para no usar el total del dia en curso.
    counts_per_day = day_key.groupby(day_key.values).size()
    prev_avg_bars = counts_per_day.shift(1).rolling(5, min_periods=1).mean()
    session_len_est = day_key.map(prev_avg_bars)

    half_threshold = session_len_est / 2.0
    in_first_half = bars_since_open < half_threshold

    # Cierre forzado cerca del final de la sesion, estimado con el mismo
    # historial (no con el total real del dia en curso).
    forced_close = bars_since_open >= (session_len_est - 1)

    out = pd.DataFrame(index=common_idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["bars_since_open"] = bars_since_open
    out["session_len_est"] = session_len_est
    out["in_first_half"] = in_first_half.fillna(False)
    out["forced_close"] = forced_close.fillna(False)
    return out


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    return _session_context(df_a, df_b, lookback, z_window)


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    ind = _session_context(df_a, df_b, lookback, z_window)
    idx = ind.index

    z_vals = ind["z"].values
    first_half_vals = ind["in_first_half"].values
    forced_vals = ind["forced_close"].values
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if not np.isnan(zi) and first_half_vals[i]:
                if zi > z_entry:
                    # spread CARO: vender qqq / comprar ndx -> largo spread
                    entradas_largo[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi < -z_entry:
                    # spread BARATO: comprar qqq / vender ndx -> corto spread
                    entradas_corto[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if not np.isnan(zi):
                if position == 1 and zi <= z_exit:
                    exit_now = True
                elif position == -1 and zi >= -z_exit:
                    exit_now = True

            if forced_vals[i]:
                exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto