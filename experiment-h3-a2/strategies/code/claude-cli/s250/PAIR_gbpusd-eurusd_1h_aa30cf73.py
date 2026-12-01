import numpy as np
import pandas as pd

# Convención de instrumentos (según el enunciado "Instrumentos: gbpusd, eurusd"):
#   df_a -> gbpusd (pata "cara"/dependiente)
#   df_b -> eurusd (pata de cobertura/independiente)
# "Largo spread" = comprar gbpusd, vender eurusd (residuo barato).
# "Corto spread" = vender gbpusd, comprar eurusd (residuo caro).

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "z_n": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov_ab = log_a.rolling(beta_n).cov(log_b)
    var_b = log_b.rolling(beta_n).var()
    beta = cov_ab / var_b

    residual = log_a - beta * log_b

    resid_mean = residual.rolling(z_n).mean()
    resid_std = residual.rolling(z_n).std()
    z = (residual - resid_mean) / resid_std

    resid_std_median = resid_std.rolling(beta_n).median()
    dispersion_ok = resid_std > resid_std_median

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["residual"] = residual
    out["resid_mean"] = resid_mean
    out["resid_std"] = resid_std
    out["z"] = z
    out["resid_std_median"] = resid_std_median
    out["dispersion_ok"] = dispersion_ok
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max)
    z = ind["z"]
    beta = ind["beta"]
    dispersion_ok = ind["dispersion_ok"]

    idx = df_a.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_beta_sign = np.nan

    for i in range(n):
        zi = z.iloc[i]
        beta_i = beta.iloc[i]
        disp_i = dispersion_ok.iloc[i]

        if pd.isna(zi) or pd.isna(beta_i) or pd.isna(disp_i):
            continue

        beta_sign = 1.0 if beta_i > 0 else (-1.0 if beta_i < 0 else 0.0)
        exited_this_bar = False

        if position != 0:
            bars_in_pos += 1
            exit_signal = (abs(zi) < z_exit) or (bars_in_pos >= hold_max)

            if (
                not exit_signal
                and not np.isnan(prev_beta_sign)
                and beta_sign != 0.0
                and prev_beta_sign != 0.0
                and beta_sign != prev_beta_sign
            ):
                exit_signal = True

            if exit_signal:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            if bool(disp_i) and zi < -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif bool(disp_i) and zi > z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0

        prev_beta_sign = beta_sign

    return long_entries, long_exits, short_entries, short_exits