import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.2, 1.0, "float"),
    "z_stop": (3.0, 7.0, "float"),
    "gap_share": (0.3, 0.95, "float"),
}


def _spread_components(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    diff_s = s.diff()

    sigma = diff_s.rolling(window=ventana, min_periods=ventana).std()
    s_ref = s.rolling(window=ventana, min_periods=ventana).mean()
    d = s - s_ref

    idx = s.index
    date = pd.Series(idx.normalize(), index=idx)

    prev_date = date.shift(1)
    is_first_bar = (date != prev_date)
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = False  # sin sesion previa no hay hueco que medir

    last_ts_per_day = pd.Series(idx, index=idx).groupby(date).transform("last")
    is_last_bar = pd.Series(idx, index=idx) == last_ts_per_day

    overnight_gap = diff_s.where(is_first_bar)

    return s, s_ref, sigma, d, is_first_bar, is_last_bar, overnight_gap


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, gap_share):
    s, s_ref, sigma, d, is_first_bar, is_last_bar, overnight_gap = _spread_components(
        df_a, df_b, ventana
    )

    gap_abs_share = (overnight_gap.abs() / d.abs().replace(0.0, np.nan))
    gap_same_sign = np.sign(overnight_gap) == np.sign(d)
    gap_ok = is_first_bar & gap_same_sign & (gap_abs_share >= gap_share)
    gap_ok = gap_ok.fillna(False)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["s_ref"] = s_ref
    out["sigma"] = sigma
    out["d"] = d
    out["overnight_gap"] = overnight_gap
    out["gap_ok"] = gap_ok
    out["is_first_bar"] = is_first_bar
    out["is_last_bar"] = is_last_bar
    out["z_entrada_level"] = z_entrada * sigma
    out["z_salida_level"] = z_salida * sigma
    out["z_stop_level"] = z_stop * sigma
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, gap_share):
    s, s_ref, sigma, d, is_first_bar, is_last_bar, overnight_gap = _spread_components(
        df_a, df_b, ventana
    )

    valid = sigma.notna() & (sigma > 0) & s_ref.notna()

    gap_abs_share = (overnight_gap.abs() / d.abs().replace(0.0, np.nan))
    gap_same_sign = np.sign(overnight_gap) == np.sign(d)
    gap_ok = is_first_bar & gap_same_sign & (gap_abs_share >= gap_share)
    gap_ok = gap_ok.fillna(False)

    entry_raw = (
        valid
        & is_first_bar
        & (d.abs() > z_entrada * sigma)
        & gap_ok
    )

    entradas_largo = entry_raw & (d < 0)
    entradas_corto = entry_raw & (d > 0)

    # Las salidas se evalu an en todas las barras y de forma simetrica en
    # magnitud (no dependen del signo de d), para que un giro del spread que
    # cruce directamente de un extremo al otro en una sola barra quede
    # cerrado en esa misma barra, antes o a la vez que se abriria la
    # direccion contraria.
    exit_revert = valid & (d.abs() < z_salida * sigma)
    exit_stop = valid & (d.abs() > z_stop * sigma)
    exit_session_end = is_last_bar

    exit_any = (exit_revert | exit_stop | exit_session_end).fillna(False)

    salidas_largo = exit_any.copy()
    salidas_corto = exit_any.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto