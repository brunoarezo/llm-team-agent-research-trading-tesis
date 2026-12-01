import numpy as np
import pandas as pd

# Instrumentos: A = xagusd (plata), B = xauusd (oro)

PARAM_SPACE = {
    "n_act": (5, 60, "int"),        # ventana de la media móvil de volumen para medir actividad relativa
    "k_act": (0.3, 2.5, "float"),   # umbral de divergencia de actividad entre patas
    "frac_rev": (0.3, 2.0, "float"),# fracción del desplazamiento de entrada que debe revertir para salir
    "hold_max": (4, 48, "int"),     # barras máximas en posición (30min c/u)
}


def _common_index(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return idx.sort_values()


def indicators(df_a, df_b, n_act, k_act, frac_rev, hold_max):
    idx = _common_index(df_a, df_b)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a = a["close"].pct_change()
    ret_b = b["close"].pct_change()

    vol_ma_a = a["volume"].rolling(n_act, min_periods=n_act).mean()
    vol_ma_b = b["volume"].rolling(n_act, min_periods=n_act).mean()

    act_a = a["volume"] / vol_ma_a
    act_b = b["volume"] / vol_ma_b

    d_act = act_a - act_b          # divergencia de actividad
    r_rel = ret_a - ret_b          # retorno relativo de la barra (A - B)

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["act_a"] = act_a
    out["act_b"] = act_b
    out["D"] = d_act
    out["r"] = r_rel
    return out


def generate_signals(df_a, df_b, n_act, k_act, frac_rev, hold_max):
    ind = indicators(df_a, df_b, n_act, k_act, frac_rev, hold_max)
    idx = ind.index
    n = len(idx)

    D = ind["D"].to_numpy()
    r = ind["r"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0            # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_disp = 0.0      # retorno relativo de la barra de entrada
    cum_r = 0.0           # retorno relativo acumulado desde la entrada (excluye la barra de entrada)
    bars_held = 0

    for i in range(n):
        di = D[i]
        ri = r[i]

        if np.isnan(di) or np.isnan(ri):
            continue

        if state == 0:
            # Barato: divergencia de actividad con caída de la plata frente al oro -> largo spread
            if di > k_act and ri < 0:
                state = 1
                entry_disp = ri
                cum_r = 0.0
                bars_held = 0
                entradas_largo[i] = True
            # Caro: divergencia de actividad con subida de la plata frente al oro -> corto spread
            elif di > k_act and ri > 0:
                state = -1
                entry_disp = ri
                cum_r = 0.0
                bars_held = 0
                entradas_corto[i] = True
            # si di > k_act y ri == 0, o di <= k_act: no se hace nada
        else:
            cum_r += ri
            bars_held += 1

            reverted = False
            if state == 1:
                # entry_disp < 0: se busca reversión al alza de al menos frac_rev * |entry_disp|
                if cum_r >= frac_rev * abs(entry_disp):
                    reverted = True
            else:
                # entry_disp > 0: se busca reversión a la baja de al menos frac_rev * |entry_disp|
                if cum_r <= -frac_rev * abs(entry_disp):
                    reverted = True

            if reverted or bars_held >= hold_max:
                if state == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                state = 0
                entry_disp = 0.0
                cum_r = 0.0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto