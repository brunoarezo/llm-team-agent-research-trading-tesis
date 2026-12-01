import numpy as np
import pandas as pd

# Percentil "alto" de volatilidad que define un pico reciente (constante fija:
# no es parámetro libre porque no cambia el comportamiento cualitativo de la
# tesis, solo cuán exigente es la definición de "pico").
PCT_ALTO = 0.85

# Barras máximas en posición (salida por tiempo obligatoria). Constante fija
# por límite de 5 parámetros libres; el resto de la lógica de salida (cruce
# bajo la mediana de volatilidad) sí depende de parámetros libres.
HOLD_MAX = 60

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "ventana_larga": (100, 500, "int"),
    "ultimas_k": (5, 40, "int"),
    "ratio_caida": (0.3, 0.8, "float"),
    "ma_n": (20, 200, "int"),
}


def indicators(df, vol_n, ventana_larga, ultimas_k, ratio_caida, ma_n):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    v = log_ret.rolling(vol_n).std()

    v_pct_alto = v.rolling(ventana_larga).quantile(PCT_ALTO)
    v_median = v.rolling(ventana_larga).median()
    v_max_k = v.rolling(ultimas_k).max()
    ma = close.rolling(ma_n).mean()

    # 1 si en la barra actual la vol superó su percentil alto (causal: el
    # percentil se calcula con la ventana que termina en esa misma barra).
    fue_alta = (v > v_pct_alto).astype(float)
    # 1 si hubo al menos una barra "alta" dentro de las últimas ultimas_k barras.
    pico_reciente = fue_alta.rolling(ultimas_k).max()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "v": v,
            "v_pct_alto": v_pct_alto,
            "v_median": v_median,
            "v_max_k": v_max_k,
            "ma": ma,
            "pico_reciente": pico_reciente,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, ventana_larga, ultimas_k, ratio_caida, ma_n):
    ind = indicators(df, vol_n, ventana_larga, ultimas_k, ratio_caida, ma_n)
    close = df["close"]

    cond_pico = (ind["pico_reciente"] >= 1.0).fillna(False)
    cond_caida = (ind["v"] < (ratio_caida * ind["v_max_k"])).fillna(False)
    cond_tendencia = (close > ind["ma"]).fillna(False)

    entradas_candidatas = (cond_pico & cond_caida & cond_tendencia)
    salida_por_vol = (ind["v"] < ind["v_median"]).fillna(False)

    n = len(df)
    # Copias explícitas y escribibles: nunca se muta el array subyacente de
    # ningún Series/DataFrame original (eso provoca "read-only").
    cand_arr = entradas_candidatas.to_numpy(copy=True)
    salida_vol_arr = salida_por_vol.to_numpy(copy=True)

    actual_entries = np.zeros(n, dtype=bool)
    actual_exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if salida_vol_arr[i] or bars_held >= HOLD_MAX:
                actual_exits[i] = True
                in_position = False
                entry_idx = -1

        if (not in_position) and cand_arr[i]:
            actual_entries[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(actual_entries, index=df.index)
    exits = pd.Series(actual_exits, index=df.index)

    return entries, exits