import math
import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_dose": (0.2, 1.3, "float"),
    "w_sigma": (20, 150, "int"),
    "target_mult": (0.15, 1.5, "float"),
    "hold_cycles": (1, 2, "int"),
}


def indicators(df, k_dose, w_sigma, target_mult, hold_cycles):
    close = df["close"]
    hour = df.index.hour

    operable = hour != 0  # la barra de hora 0 nunca se evalua

    log_ret = np.log(close / close.shift(1))
    oper_ret = log_ret.where(operable)

    # sigma_bar: desviacion de las ultimas w_sigma barras OPERABLES, sin
    # incluir la barra actual (shift(1) dentro de la subserie operable),
    # por lo que no hay informacion futura.
    oper_vals = oper_ret.dropna()
    min_p = max(5, w_sigma // 3)
    sigma_oper = oper_vals.rolling(w_sigma, min_periods=min_p).std().shift(1)
    sigma_bar = sigma_oper.reindex(df.index)

    # dosis fixing a fixing: valida unicamente en barras de hora 16, donde
    # close.shift(1) es el cierre de la barra de hora 12 del mismo dia.
    close_prev = close.shift(1)
    ret_fix = close / close_prev - 1.0
    is_h16 = hour == 16
    z = (ret_fix / sigma_bar).where(is_h16)

    # nivel de referencia continuo del objetivo (ilustrativo, usando el
    # propio cierre como ancla hipotetica; el objetivo real usado en
    # generate_signals ancla en el precio de entrada efectivo).
    target_ref = close * (1.0 + target_mult * sigma_bar * math.sqrt(5.0))

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "sigma_bar": sigma_bar,
            "ret_fix": ret_fix,
            "z": z,
            "target_ref": target_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_dose, w_sigma, target_mult, hold_cycles):
    ind = indicators(df, k_dose, w_sigma, target_mult, hold_cycles)

    hour = df.index.hour.values
    operable = hour != 0

    z = ind["z"].values
    sigma_bar = ind["sigma_bar"].values

    open_ = df["open"].values
    high = df["high"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    bars_per_cycle = 6  # 24h de reloj a 4h por barra
    exit_due_idx = -1
    entry_price = np.nan
    entry_sigma = np.nan
    in_position = False

    for i in range(n):
        if not in_position:
            # entrada al OPEN de la barra de hora 20, usando z de la barra
            # de hora 16 inmediatamente anterior (ya impresa, sin lookahead)
            if hour[i] == 20 and i >= 1:
                z_prev = z[i - 1]
                if not math.isnan(z_prev) and z_prev >= k_dose:
                    sig_prev = sigma_bar[i - 1]
                    if not math.isnan(sig_prev) and sig_prev > 0:
                        entries[i] = True
                        in_position = True
                        entry_price = open_[i]
                        entry_sigma = sig_prev
                        exit_due_idx = i + hold_cycles * bars_per_cycle
            continue

        # con posicion abierta: salida anticipada por objetivo en barras
        # operables (la barra de hora 0 se atraviesa sin evaluar objetivo)
        hit_target = False
        if operable[i]:
            target_level = entry_price * (1.0 + target_mult * entry_sigma * math.sqrt(5.0))
            if high[i] >= target_level:
                hit_target = True

        if hit_target:
            exits[i] = True
            in_position = False
            entry_price = np.nan
            entry_sigma = np.nan
            exit_due_idx = -1
        elif i >= exit_due_idx:
            exits[i] = True
            in_position = False
            entry_price = np.nan
            entry_sigma = np.nan
            exit_due_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits