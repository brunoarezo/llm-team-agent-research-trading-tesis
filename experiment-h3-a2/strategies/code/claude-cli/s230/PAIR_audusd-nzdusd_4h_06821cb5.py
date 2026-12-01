import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (5, 60, "int"),
    "std_n": (10, 120, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _compute_core(df_a, df_b, ret_n, std_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change(ret_n)
    ret_b = close_b.pct_change(ret_n)

    diff = ret_a - ret_b
    diff_mean = diff.rolling(std_n, min_periods=std_n).mean()
    diff_std = diff.rolling(std_n, min_periods=std_n).std()

    z = (diff - diff_mean) / diff_std.replace(0.0, np.nan)

    abs_a = ret_a.abs()
    abs_b = ret_b.abs()
    total = abs_a + abs_b
    contrib_a = abs_a / total.replace(0.0, np.nan)

    # Dislocación causada por UNA sola pata: una de las dos concentra la
    # mayor parte del movimiento absoluto reciente (>=65%), en vez de exigir
    # solo un z-score del diferencial que también dispararía si ambas patas
    # se mueven juntas de forma correlacionada.
    single_leg = (contrib_a >= 0.65) | (contrib_a <= 0.35)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["diff_mean"] = diff_mean
    out["diff_std"] = diff_std
    out["z"] = z
    out["contrib_a"] = contrib_a
    out["single_leg"] = single_leg
    return out


def indicators(df_a, df_b, ret_n, std_n, z_in, z_out, hold_max):
    core = _compute_core(df_a, df_b, ret_n, std_n)
    core["z_in"] = z_in
    core["z_out"] = z_out
    core["hold_max"] = float(hold_max)
    return core


def generate_signals(df_a, df_b, ret_n, std_n, z_in, z_out, hold_max):
    core = _compute_core(df_a, df_b, ret_n, std_n)
    z = core["z"]
    single_leg = core["single_leg"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    single_vals = single_leg.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not (zi != zi)  # no NaN

        if position == 0:
            if valid and single_vals[i]:
                if zi < -z_in:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_in:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            force_exit = bars_in_pos >= hold_max
            revert_exit = valid and (-z_out <= zi <= z_out)

            if position == 1 and (revert_exit or force_exit):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (revert_exit or force_exit):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto