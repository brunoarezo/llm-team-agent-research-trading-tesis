import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),      # ventana para el percentil de volumen (choque de liquidez)
    "d": (1.0, 3.0, "float"),         # múltiplo de asimetría entre retornos plata/oro
    "vol_pctl": (0.60, 0.95, "float"),# percentil de volumen que define "choque" de tics
    "H": (4, 48, "int"),              # barras máximas de mantenimiento (stop temporal)
    "rev_frac": (0.2, 0.8, "float"),  # fracción de reversión de la divergencia para salir
}


def indicators(df_a, df_b, ventana, d, vol_pctl, H, rev_frac):
    """
    df_a = XAUUSD (oro), df_b = XAGUSD (plata).
    Expone los valores continuos usados para detectar el choque asimétrico:
    retornos por pata, divergencia (ret_plata - ret_oro), ratio de choque,
    umbrales de volumen (rolling, causales) y las banderas de choque por pata.
    """
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    divergence = ret_b - ret_a
    eps = 1e-12
    ratio = ret_b.abs() / (ret_a.abs() + eps)

    # Umbral de percentil de volumen, ventana trailing (sin centrar, sin mirar al futuro)
    vol_thresh_a = df_a["volume"].rolling(ventana, min_periods=ventana).quantile(vol_pctl)
    vol_thresh_b = df_b["volume"].rolling(ventana, min_periods=ventana).quantile(vol_pctl)

    shock_a = df_a["volume"] > vol_thresh_a
    shock_b = df_b["volume"] > vol_thresh_b
    asym_shock = shock_b & (~shock_a)  # choque de tics solo en la pata de plata

    trigger = (ratio > d) & asym_shock

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["divergence"] = divergence
    out["ratio"] = ratio
    out["vol_thresh_a"] = vol_thresh_a
    out["vol_thresh_b"] = vol_thresh_b
    out["shock_a"] = shock_a
    out["shock_b"] = shock_b
    out["asym_shock"] = asym_shock
    out["trigger"] = trigger
    return out


def generate_signals(df_a, df_b, ventana, d, vol_pctl, H, rev_frac):
    ind = indicators(df_a, df_b, ventana, d, vol_pctl, H, rev_frac)
    idx = ind.index
    n = len(ind)

    ret_a = ind["ret_a"].to_numpy()
    ret_b = ind["ret_b"].to_numpy()
    divergence = ind["divergence"].to_numpy()
    trigger = ind["trigger"].to_numpy(dtype=bool)

    valid = ~np.isnan(ret_a) & ~np.isnan(ret_b) & ~np.isnan(divergence)
    long_trig = trigger & valid & (ret_b > 0)   # plata subió desproporcionadamente -> "caro"
    short_trig = trigger & valid & (ret_b < 0)  # plata cayó desproporcionadamente -> "barato"

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0     # 0 = flat, 1 = largo spread, -1 = corto spread
    entry_i = -1
    D0 = 0.0
    running_T = 0.0
    two_d = 2.0 * d
    eps = 1e-12

    for i in range(n):
        if position == 0:
            if long_trig[i]:
                position = 1
                entry_i = i
                D0 = divergence[i]
                running_T = D0
                entradas_largo[i] = True
            elif short_trig[i]:
                position = -1
                entry_i = i
                D0 = divergence[i]
                running_T = D0
                entradas_corto[i] = True
            continue

        # posición abierta: actualizar divergencia acumulada desde la entrada
        if i > entry_i and not np.isnan(divergence[i]):
            running_T += divergence[i]

        bars_held = i - entry_i
        frac_reverted = (1.0 - running_T / D0) if abs(D0) > eps else 0.0
        time_hit = bars_held >= H

        adverse_stop = False
        if not np.isnan(ret_a[i]) and not np.isnan(ret_b[i]):
            fresh_ratio_ok = abs(ret_b[i]) > two_d * abs(ret_a[i])
            if position == 1 and ret_b[i] > 0 and fresh_ratio_ok:
                adverse_stop = True
            elif position == -1 and ret_b[i] < 0 and fresh_ratio_ok:
                adverse_stop = True

        target_hit = frac_reverted >= rev_frac

        if position == 1 and (target_hit or time_hit or adverse_stop):
            salidas_largo[i] = True
            position, entry_i, D0, running_T = 0, -1, 0.0, 0.0
        elif position == -1 and (target_hit or time_hit or adverse_stop):
            salidas_corto[i] = True
            position, entry_i, D0, running_T = 0, -1, 0.0, 0.0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )