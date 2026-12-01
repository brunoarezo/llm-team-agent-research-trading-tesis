import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (100, 300, "int"),       # barras para estimar sigma de retornos de cada pata
    "n_shock": (2, 14, "int"),          # horizonte (barras) del retorno que define el choque
    "k_shock": (1.0, 4.0, "float"),     # múltiplo de sigma que exige el choque en gbpjpy
    "recuperacion": (0.3, 1.8, "float"),# fracción de la dislocación inicial que debe recuperarse
    "hold_max": (5, 60, "int"),         # barras máximas en posición
}


def indicators(df_a, df_b, ventana, n_shock, k_shock, recuperacion, hold_max):
    # df_a = gbpjpy, df_b = eurjpy
    idx = df_a.index
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a_1 = log_a.diff()
    ret_b_1 = log_b.diff()

    sigma_a = ret_a_1.rolling(ventana).std()
    sigma_b = ret_b_1.rolling(ventana).std()

    r_a = log_a.diff(n_shock)  # retorno de n_shock barras, solo pasado
    r_b = log_b.diff(n_shock)

    scale = math.sqrt(n_shock)
    z_a = r_a / (sigma_a * scale)
    z_b = r_b / (sigma_b * scale)

    spread_level = log_a - log_b  # cancela el driver común del yen

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["sigma_a"] = sigma_a
    out["sigma_b"] = sigma_b
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread_level"] = spread_level
    out["k_shock_ref"] = k_shock
    out["recuperacion_ref"] = recuperacion
    out["hold_max_ref"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, n_shock, k_shock, recuperacion, hold_max):
    ind = indicators(df_a, df_b, ventana, n_shock, k_shock, recuperacion, hold_max)
    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_a = ind["z_a"].to_numpy()
    z_b = ind["z_b"].to_numpy()
    spread_level = ind["spread_level"].to_numpy()
    r_a = ind["r_a"].to_numpy()

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_spread = np.nan
    entry_disloc = np.nan
    bars_in_pos = 0

    warmup = max(ventana, n_shock)

    for i in range(warmup, n):
        za = z_a[i]
        zb = z_b[i]
        if np.isnan(za) or np.isnan(zb):
            continue

        # dislocación aislada de la libra: gbpjpy se mueve, eurjpy no
        shock_long = (za < -k_shock) and (abs(zb) < 0.5)
        shock_short = (za > k_shock) and (abs(zb) < 0.5)

        if pos == 1:
            bars_in_pos += 1
            recovered = (spread_level[i] - entry_spread) >= recuperacion * entry_disloc
            timed_out = bars_in_pos >= hold_max
            # si aparece el choque contrario, se cierra en esta misma barra:
            # nunca se abre la posición opuesta sin haber salido antes.
            if recovered or timed_out or shock_short:
                exits_long.iloc[i] = True
                pos = 0
                entry_spread = np.nan
                entry_disloc = np.nan
                bars_in_pos = 0

        elif pos == -1:
            bars_in_pos += 1
            recovered = (entry_spread - spread_level[i]) >= recuperacion * entry_disloc
            timed_out = bars_in_pos >= hold_max
            if recovered or timed_out or shock_long:
                exits_short.iloc[i] = True
                pos = 0
                entry_spread = np.nan
                entry_disloc = np.nan
                bars_in_pos = 0

        else:
            # plano: shock_long y shock_short son mutuamente excluyentes
            # porque za no puede ser a la vez < -k_shock y > +k_shock.
            if shock_long:
                entries_long.iloc[i] = True
                pos = 1
                entry_spread = spread_level[i]
                entry_disloc = max(abs(r_a[i]), 1e-9)
                bars_in_pos = 0
            elif shock_short:
                entries_short.iloc[i] = True
                pos = -1
                entry_spread = spread_level[i]
                entry_disloc = max(abs(r_a[i]), 1e-9)
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short