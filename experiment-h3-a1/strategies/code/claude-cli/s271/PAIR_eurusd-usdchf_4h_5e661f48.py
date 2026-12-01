import numpy as np
import pandas as pd


PARAM_SPACE = {
    "disp_n": (3, 15, "int"),      # ventana (barras) para medir el choque de un solo lado
    "vol_n": (10, 80, "int"),      # ventana (barras) para normalizar por volatilidad propia y para el decil de actividad
    "z_in": (0.5, 3.0, "float"),   # umbral de dispersion normalizada para entrar
    "z_out": (0.0, 1.5, "float"),  # umbral de dispersion normalizada para salir (cerca de la paridad)
    "hold_max": (5, 60, "int"),    # maximo de barras en la posicion antes de forzar el cierre
}


def _rolling_pct_rank_last(window):
    # posicion percentil (0..1) del ultimo valor de la ventana dentro de la propia ventana.
    # usa solo datos de la ventana (pasado + barra actual), sin fuga de futuro.
    last = window[-1]
    return np.mean(window <= last)


def indicators(df_a, df_b, disp_n, vol_n, z_in, z_out, hold_max):
    idx = df_a.index
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(idx)
    vol_a_raw = df_a["volume"]
    vol_b_raw = df_b["volume"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret1_a = log_a.diff()
    ret1_b = log_b.diff()

    # retorno de disp_n barras (usa solo close actual y close de hace disp_n barras: causal)
    ret_disp_a = log_a - log_a.shift(disp_n)
    ret_disp_b = log_b - log_b.shift(disp_n)

    # desviacion de retornos de 1 barra sobre vol_n barras (propia de cada pata)
    vol_std_a = ret1_a.rolling(vol_n, min_periods=vol_n).std()
    vol_std_b = ret1_b.rolling(vol_n, min_periods=vol_n).std()

    scale = np.sqrt(disp_n)
    norm_a = ret_disp_a / (vol_std_a * scale)          # retorno normalizado de eurusd
    norm_b = ret_disp_b / (vol_std_b * scale)           # retorno normalizado de usdchf
    # pata sintetica (-1)*usdchf normalizada = -norm_b
    norm_synthetic_b = -norm_b

    # diferencia entre retorno normalizado de eurusd y el de la pata sintetica (-usdchf)
    diff = norm_a - norm_synthetic_b  # equivale a norm_a + norm_b

    # actividad de tics: proxy = volumen combinado de ambas patas en la barra,
    # comparado (percentil) contra las ultimas vol_n barras de esa misma serie.
    combined_volume = (vol_a_raw + vol_b_raw).astype(float)
    activity_pct = combined_volume.rolling(vol_n, min_periods=vol_n).apply(
        _rolling_pct_rank_last, raw=True
    )

    out = pd.DataFrame(index=idx)
    out["ret_disp_a"] = ret_disp_a
    out["ret_disp_b"] = ret_disp_b
    out["vol_std_a"] = vol_std_a
    out["vol_std_b"] = vol_std_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["norm_synthetic_b"] = norm_synthetic_b
    out["diff"] = diff
    out["activity_pct"] = activity_pct
    out["entry_long_level"] = -z_in
    out["entry_short_level"] = z_in
    out["exit_long_level"] = -z_out
    out["exit_short_level"] = z_out
    return out


def generate_signals(df_a, df_b, disp_n, vol_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, disp_n, vol_n, z_in, z_out, hold_max)
    diff = ind["diff"]
    activity_ok = ind["activity_pct"] < 0.9  # no estar en el decil superior de actividad

    idx = diff.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    diff_vals = diff.to_numpy()
    act_vals = activity_ok.to_numpy()

    for i in range(n):
        d = diff_vals[i]
        act = act_vals[i]
        valid = np.isfinite(d) and bool(act) if not pd.isna(act) else False
        valid = valid and not pd.isna(d)

        state_start = state

        if state_start == 1:
            bars_held += 1
            if not pd.isna(d) and (d > -z_out or bars_held >= hold_max):
                exits_long[i] = True
                state = 0
                bars_held = 0
        elif state_start == -1:
            bars_held += 1
            if not pd.isna(d) and (d < z_out or bars_held >= hold_max):
                exits_short[i] = True
                state = 0
                bars_held = 0

        if state_start == 0 and valid:
            if d < -z_in:
                entries_long[i] = True
                state = 1
                bars_held = 0
            elif d > z_in:
                entries_short[i] = True
                state = -1
                bars_held = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short