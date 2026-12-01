import pandas as pd
import numpy as np


PARAM_SPACE = {
    "act_n": (10, 100, "int"),          # ventana de la SMA de volumen (actividad "normal")
    "act_k": (1.2, 4.0, "float"),       # cuántas veces debe superar xagusd a xauusd en actividad relativa
    "exit_k": (0.6, 1.4, "float"),      # umbral de reversión de la actividad relativa para cerrar
    "hold_max": (5, 150, "int"),        # barras máximas en la posición
    "min_ret_diff": (0.0001, 0.02, "float"),  # diferencial mínimo de retorno xagusd-xauusd para validar la dislocación
}


def indicators(df_a, df_b, act_n, act_k, exit_k, hold_max, min_ret_diff):
    # df_a = xauusd, df_b = xagusd
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    sma_vol_a = vol_a.rolling(window=act_n, min_periods=act_n).mean()
    sma_vol_b = vol_b.rolling(window=act_n, min_periods=act_n).mean()

    # actividad relativa de cada pata frente a su propia norma reciente
    act_ratio_a = vol_a / sma_vol_a
    act_ratio_b = vol_b / sma_vol_b

    # dislocación de actividad: cuánto se dispara la plata frente al oro (ancla estacionaria)
    act_rel = act_ratio_b / act_ratio_a

    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()
    ret_diff = ret_b - ret_a

    out = pd.DataFrame(index=df_a.index)
    out["act_ratio_a"] = act_ratio_a
    out["act_ratio_b"] = act_ratio_b
    out["act_rel"] = act_rel
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ret_diff"] = ret_diff
    return out


def generate_signals(df_a, df_b, act_n, act_k, exit_k, hold_max, min_ret_diff):
    ind = indicators(df_a, df_b, act_n, act_k, exit_k, hold_max, min_ret_diff)

    act_rel = ind["act_rel"]
    ret_b = ind["ret_b"]
    ret_diff = ind["ret_diff"]

    dislocacion = act_rel > act_k

    # spread barato: plata se dispara sola al alza con actividad forzada -> comprar xauusd, vender xagusd
    raw_long = dislocacion & (ret_b > 0) & (ret_diff > min_ret_diff)

    # spread caro: plata se dispara sola a la baja con actividad forzada -> vender xauusd, comprar xagusd
    raw_short = dislocacion & (ret_b < 0) & (ret_diff < -min_ret_diff)

    raw_long = raw_long.fillna(False).to_numpy()
    raw_short = raw_short.fillna(False).to_numpy()
    reversion = (act_rel < exit_k).fillna(False).to_numpy()

    n = len(df_a.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        if position == 0:
            if raw_long[i]:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif raw_short[i]:
                entradas_corto[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if reversion[i] or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if reversion[i] or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto