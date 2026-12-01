import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_sesiones": (15, 80, "int"),
    "umbral_entrada": (0.5, 2.5, "float"),
    "factor_filtro_rango": (0.5, 1.5, "float"),
    "horizonte_barras": (6, 24, "int"),
}


def _session_stats(df):
    """
    Para cada barra de 1h dentro de la ventana horaria 00:00-08:00 UTC
    (sesion asiatica), calcula de forma causal:
      - retorno de la sesion (close_actual / open_apertura_sesion - 1)
      - rango de la sesion normalizado por el open de apertura
    y devuelve SOLO los valores en la ultima barra de la ventana (hora==7,
    que cierra a las 08:00), ya que es el unico momento en que la sesion
    completa es conocida sin usar datos futuros.
    """
    hour = df.index.hour
    is_asian = (hour >= 0) & (hour <= 7)

    asian = df.loc[is_asian, ["open", "high", "low", "close"]].copy()
    asian["session_date"] = asian.index.normalize()

    grp = asian.groupby("session_date")
    session_open = grp["open"].transform("first")
    running_high = grp["high"].cummax()
    running_low = grp["low"].cummin()

    session_ret = asian["close"] / session_open - 1.0
    session_range = (running_high - running_low) / session_open

    is_close_bar = asian.index.hour == 7

    ret_close = session_ret[is_close_bar]
    range_close = session_range[is_close_bar]
    return ret_close, range_close


def indicators(df_a, df_b, ventana_sesiones, umbral_entrada, factor_filtro_rango, horizonte_barras):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a, range_a = _session_stats(a)
    ret_b, range_b = _session_stats(b)

    session_idx = ret_a.index.intersection(ret_b.index).sort_values()
    ret_a = ret_a.loc[session_idx]
    ret_b = ret_b.loc[session_idx]
    range_a = range_a.loc[session_idx]
    range_b = range_b.loc[session_idx]

    # normalizacion causal: std/mediana sobre las N sesiones PREVIAS cerradas
    # (shift(1) excluye la sesion actual, evitando cualquier fuga de datos)
    std_a = ret_a.shift(1).rolling(ventana_sesiones, min_periods=5).std()
    std_b = ret_b.shift(1).rolling(ventana_sesiones, min_periods=5).std()
    med_range_a = range_a.shift(1).rolling(ventana_sesiones, min_periods=5).median()
    med_range_b = range_b.shift(1).rolling(ventana_sesiones, min_periods=5).median()

    r_a_norm = ret_a / std_a.replace(0.0, np.nan)
    r_b_norm = ret_b / std_b.replace(0.0, np.nan)
    d = r_a_norm - r_b_norm

    filtro_rango = (
        (range_a > factor_filtro_rango * med_range_a)
        | (range_b > factor_filtro_rango * med_range_b)
    ).astype(float)

    sessions_df = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "std_a": std_a,
            "std_b": std_b,
            "range_a": range_a,
            "range_b": range_b,
            "med_range_a": med_range_a,
            "med_range_b": med_range_b,
            "d": d,
            "filtro_rango": filtro_rango,
        },
        index=session_idx,
    )

    # se realinea con el marco horario completo: NaN fuera de las barras de
    # cierre de sesion asiatica, que es cuando la senal existe
    return sessions_df.reindex(idx)


def generate_signals(df_a, df_b, ventana_sesiones, umbral_entrada, factor_filtro_rango, horizonte_barras):
    idx = df_a.index.intersection(df_b.index).sort_values()
    ind = indicators(df_a, df_b, ventana_sesiones, umbral_entrada, factor_filtro_rango, horizonte_barras)
    ind = ind.reindex(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = ind["d"].to_numpy()
    filtro_vals = ind["filtro_rango"].to_numpy()
    n = len(idx)

    position = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_d = 0.0
    entry_pos_idx = -1

    for i in range(n):
        d_i = d_vals[i]
        filtro_i = filtro_vals[i]
        has_signal = (not np.isnan(d_i)) and (not np.isnan(filtro_i)) and (filtro_i > 0.5)

        if position == 0:
            if has_signal:
                if d_i < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    position = 1
                    entry_d = d_i
                    entry_pos_idx = i
                elif d_i > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    position = -1
                    entry_d = d_i
                    entry_pos_idx = i
        else:
            bars_held = i - entry_pos_idx
            exit_time = bars_held >= horizonte_barras

            exit_reversion = False
            if not np.isnan(d_i):
                exit_reversion = abs(d_i) < 0.5 * abs(entry_d)

            if exit_time or exit_reversion:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                entry_d = 0.0
                entry_pos_idx = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto