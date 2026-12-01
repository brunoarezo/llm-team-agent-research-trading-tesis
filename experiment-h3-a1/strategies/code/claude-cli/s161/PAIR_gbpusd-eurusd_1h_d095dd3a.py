import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    r1 = np.log(close_a)
    r2 = np.log(close_b)

    ret1 = r1.diff()
    ret2 = r2.diff()

    cov = ret1.rolling(beta_n).cov(ret2)
    var2 = ret2.rolling(beta_n).var()
    beta = cov / var2

    r1_diff_n = r1 - r1.shift(beta_n)
    r2_diff_n = r2 - r2.shift(beta_n)
    s = r1_diff_n - beta * r2_diff_n

    mean_s = s.rolling(z_n).mean()
    std_s = s.rolling(z_n).std()
    z = (s - mean_s) / std_s

    # contribución idiosincrática de cada pata en las últimas 3 barras,
    # escalada por su propia volatilidad de retornos en la ventana beta_n
    ret1_3 = r1 - r1.shift(3)
    ret2_3 = r2 - r2.shift(3)
    std1 = ret1.rolling(beta_n).std()
    std2 = ret2.rolling(beta_n).std()
    scaled_leg_a = (ret1_3 / std1).abs()
    scaled_leg_b = (ret2_3 / std2).abs()
    asym_a_dominant = scaled_leg_a > scaled_leg_b

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["scaled_leg_a"] = scaled_leg_a
    out["scaled_leg_b"] = scaled_leg_b
    out["asym_a_dominant"] = asym_a_dominant
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max)
    z = ind["z"].to_numpy()
    asym = ind["asym_a_dominant"].to_numpy()
    n = len(z)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    stop_level = 3.0 * z_in
    position = 0  # 0 flat, 1 largo spread (A-B), -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue
        asym_i = bool(asym[i]) if not pd.isna(asym[i]) else False

        if position == 0:
            if zi < -z_in and asym_i:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in and asym_i:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = (abs(zi) < z_out) or (bars_in_pos >= hold_max) or (abs(zi) > stop_level)
            if position == 1 and exit_now:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and exit_now:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    idx = ind.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )