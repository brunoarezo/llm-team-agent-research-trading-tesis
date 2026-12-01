import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (10, 60, "int"),
    "d_entrada": (0.3, 3.0, "float"),
    "act_min": (0.2, 3.0, "float"),
    "rev_frac": (0.2, 0.9, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df_a, df_b, vol_win, d_entrada, act_min, rev_frac, hold_max):
    """
    df_a = eurusd, df_b = gbpusd.
    Calcula retornos log de cada pata, los normaliza por su propia
    volatilidad reciente (rolling std, solo pasado) y construye el
    desacople d = ze - zg junto con la actividad conjunta.
    """
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(df_a.index).ffill()

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    std_a = r_a.rolling(window=vol_win, min_periods=vol_win).std()
    std_b = r_b.rolling(window=vol_win, min_periods=vol_win).std()

    ze = r_a / std_a
    zg = r_b / std_b

    d = ze - zg
    activity = ze.abs() + zg.abs()

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["std_a"] = std_a
    out["std_b"] = std_b
    out["ze"] = ze
    out["zg"] = zg
    out["d"] = d
    out["activity"] = activity
    return out


def generate_signals(df_a, df_b, vol_win, d_entrada, act_min, rev_frac, hold_max):
    ind = indicators(df_a, df_b, vol_win, d_entrada, act_min, rev_frac, hold_max)
    d_vals = ind["d"].values
    act_vals = ind["activity"].values
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    state = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    d_entry = np.nan   # desacople registrado en la entrada
    bars_held = 0       # barras transcurridas desde la entrada

    for i in range(n):
        di = d_vals[i]
        ai = act_vals[i]
        valid = not (np.isnan(di) or np.isnan(ai))

        if state == 0:
            if valid and ai > act_min and di < -d_entrada:
                entradas_largo.iat[i] = True
                state = 1
                d_entry = di
                bars_held = 0
            elif valid and ai > act_min and di > d_entrada:
                entradas_corto.iat[i] = True
                state = -1
                d_entry = di
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False

            if valid and not np.isnan(d_entry) and d_entry != 0:
                if np.sign(di) != np.sign(d_entry):
                    # el desacople ya cruzó a cero: reversión completa
                    recovered = 1.0
                else:
                    recovered = (abs(d_entry) - abs(di)) / abs(d_entry)
                if recovered >= rev_frac:
                    exit_now = True

            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                if state == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                state = 0
                d_entry = np.nan
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto