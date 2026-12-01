import pandas as pd
import numpy as np


PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_act": (1.2, 5.0, "float"),
    "umbral_div": (0.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _preparar(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].sort_index()
    b = df_b.loc[idx].sort_index()
    return a, b


def indicators(df_a, df_b, ventana, umbral_act, umbral_div, hold_max):
    a, b = _preparar(df_a, df_b)

    ret_a = np.log(a["close"] / a["close"].shift(1))
    ret_b = np.log(b["close"] / b["close"].shift(1))

    # proxy de actividad (nº de tics) = volumen de la barra
    act_a = a["volume"]
    act_b = b["volume"]

    # mediana histórica (barras previas, sin incluir la barra actual: sin fuga de futuro)
    med_a = act_a.shift(1).rolling(ventana, min_periods=ventana).median()
    med_b = act_b.shift(1).rolling(ventana, min_periods=ventana).median()

    ratio_act_a = act_a / med_a
    ratio_act_b = act_b / med_b

    diff_ret = ret_a - ret_b
    std_diff = diff_ret.shift(1).rolling(ventana, min_periods=ventana).std()

    cond_actividad_concentrada = (ratio_act_a > umbral_act) & (ratio_act_b <= 1.0)

    cond_barato = cond_actividad_concentrada & (diff_ret < -umbral_div * std_diff)
    cond_caro = cond_actividad_concentrada & (diff_ret > umbral_div * std_diff)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "act_a": act_a,
            "act_b": act_b,
            "med_a": med_a,
            "med_b": med_b,
            "ratio_act_a": ratio_act_a,
            "ratio_act_b": ratio_act_b,
            "diff_ret": diff_ret,
            "std_diff": std_diff,
            "cond_actividad_concentrada": cond_actividad_concentrada,
            "cond_barato": cond_barato,
            "cond_caro": cond_caro,
        },
        index=a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_act, umbral_div, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_act, umbral_div, hold_max)

    n = len(ind)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_barato = ind["cond_barato"].fillna(False).to_numpy()
    cond_caro = ind["cond_caro"].fillna(False).to_numpy()
    diff_ret = ind["diff_ret"].to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    cum_diff = 0.0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if cond_barato[i]:
                position = 1
                entry_bar = i
                cum_diff = 0.0
                el[i] = True
            elif cond_caro[i]:
                position = -1
                entry_bar = i
                cum_diff = 0.0
                ec[i] = True
        else:
            d = diff_ret[i]
            if not np.isnan(d):
                cum_diff += d

            bars_held = i - entry_bar
            salir = False

            if position == 1:
                # entró porque la diferencia acumulada era muy negativa;
                # sale cuando vuelve a cero o cambia de signo
                if cum_diff >= 0.0:
                    salir = True
            else:
                if cum_diff <= 0.0:
                    salir = True

            if bars_held >= hold_max:
                salir = True

            if salir:
                if position == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                position = 0
                entry_bar = -1
                cum_diff = 0.0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto