import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "act_k": (1.1, 3.0, "float"),
    "ret_n": (10, 60, "int"),
    "ret_k": (0.3, 2.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, vol_n, act_k, ret_n, ret_k, hold_max):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()
    ret_spread = ret_a - ret_b  # retorno relativo del spread en la barra

    vol_ma_a = df_a["volume"].rolling(vol_n, min_periods=vol_n).mean().replace(0, np.nan)
    vol_ma_b = df_b["volume"].rolling(vol_n, min_periods=vol_n).mean().replace(0, np.nan)

    vol_ratio_a = df_a["volume"] / vol_ma_a
    vol_ratio_b = df_b["volume"] / vol_ma_b

    # actividad relativa de una pata frente a la otra en la misma barra
    act_rel_b_sobre_a = vol_ratio_b / vol_ratio_a
    act_rel_a_sobre_b = vol_ratio_a / vol_ratio_b

    ret_spread_mean = ret_spread.rolling(ret_n, min_periods=ret_n).mean()
    ret_spread_std = ret_spread.rolling(ret_n, min_periods=ret_n).std().replace(0, np.nan)
    ret_spread_z = (ret_spread - ret_spread_mean) / ret_spread_std

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ret_spread"] = ret_spread
    out["vol_ratio_a"] = vol_ratio_a
    out["vol_ratio_b"] = vol_ratio_b
    out["act_rel_b_sobre_a"] = act_rel_b_sobre_a
    out["act_rel_a_sobre_b"] = act_rel_a_sobre_b
    out["ret_spread_mean"] = ret_spread_mean
    out["ret_spread_std"] = ret_spread_std
    out["ret_spread_z"] = ret_spread_z
    return out


def generate_signals(df_a, df_b, vol_n, act_k, ret_n, ret_k, hold_max):
    ind = indicators(df_a, df_b, vol_n, act_k, ret_n, ret_k, hold_max)

    ret_spread_v = ind["ret_spread"].to_numpy()
    ret_spread_z_v = ind["ret_spread_z"].to_numpy()
    act_b_a_v = ind["act_rel_b_sobre_a"].to_numpy()
    act_a_b_v = ind["act_rel_a_sobre_b"].to_numpy()

    n = len(df_a.index)
    idx = df_a.index

    valid = (
        np.isfinite(ret_spread_v)
        & np.isfinite(ret_spread_z_v)
        & np.isfinite(act_b_a_v)
        & np.isfinite(act_a_b_v)
    )

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0
    trigger_move = 0.0  # retorno relativo del spread en la barra disparadora
    cum_ret_desde_entrada = 0.0

    for i in range(n):
        if not valid[i]:
            continue

        # xtiusd con actividad muy superior a xbrusd + caida del spread -> cobertura
        # concentrada en WTI que un arbitrajista revertira: spread barato, largo.
        cond_largo = (act_b_a_v[i] > act_k) and (ret_spread_z_v[i] < -ret_k)
        # simetrico: xbrusd con actividad muy superior a xtiusd + subida del spread.
        cond_corto = (act_a_b_v[i] > act_k) and (ret_spread_z_v[i] > ret_k)

        if posicion == 0:
            if cond_largo:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
                trigger_move = ret_spread_v[i]
                cum_ret_desde_entrada = 0.0
            elif cond_corto:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
                trigger_move = ret_spread_v[i]
                cum_ret_desde_entrada = 0.0

        elif posicion == 1:
            barras_en_pos += 1
            cum_ret_desde_entrada += ret_spread_v[i]
            objetivo = -0.5 * trigger_move  # revertir la mitad de la caida disparadora
            if cum_ret_desde_entrada >= objetivo or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                trigger_move = 0.0
                cum_ret_desde_entrada = 0.0

        elif posicion == -1:
            barras_en_pos += 1
            cum_ret_desde_entrada += ret_spread_v[i]
            objetivo = -0.5 * trigger_move  # revertir la mitad de la subida disparadora
            if cum_ret_desde_entrada <= objetivo or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                trigger_move = 0.0
                cum_ret_desde_entrada = 0.0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto