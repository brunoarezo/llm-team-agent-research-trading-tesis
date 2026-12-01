import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entrada": (3, 4, "int"),
    "hora_entrada": (10, 20, "int"),
    "ret_n": (4, 24, "int"),
    "umbral_caida": (0.5, 5.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, dow_entrada, hora_entrada, ret_n, umbral_caida, hold_bars):
    out = pd.DataFrame(index=df.index)

    dow = df.index.dayofweek
    hour = df.index.hour

    out["dow"] = dow
    out["hour"] = hour

    ret_acum = df["close"].pct_change(ret_n) * 100.0
    out["ret_acum_pct"] = ret_acum

    es_dia_ventana = (dow == dow_entrada) & (hour >= hora_entrada)
    out["es_dia_ventana"] = es_dia_ventana.astype(float)

    no_liquidacion = ret_acum >= -umbral_caida
    out["no_liquidacion"] = no_liquidacion.astype(float)

    out["hold_bars_param"] = float(hold_bars)

    return out


def generate_signals(df, dow_entrada, hora_entrada, ret_n, umbral_caida, hold_bars):
    dow = df.index.dayofweek
    hour = df.index.hour

    ret_acum = df["close"].pct_change(ret_n) * 100.0

    ventana_horaria = (dow == dow_entrada) & (hour >= hora_entrada)
    no_liquidacion = ret_acum >= -umbral_caida

    # cierre previo materializado: exige que la barra anterior exista (no NaN)
    prev_close_ok = df["close"].shift(1).notna()

    entries = ventana_horaria & no_liquidacion & prev_close_ok
    entries = entries.fillna(False)

    # Evitar reentradas mientras ya estamos dentro de una posicion abierta
    # por la misma señal: solo se marca entrada en el primer True de cada
    # racha consecutiva dentro de la ventana horaria del dow_entrada.
    entries = entries & (~entries.shift(1).fillna(False))

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)

    dow_arr = dow.values

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        # No cruzar el cierre semanal del viernes: si la barra de salida
        # calculada cae en sabado/domingo o en un dow posterior al viernes,
        # se recorta a la ultima barra del viernes disponible.
        if exit_pos >= n:
            exit_pos = n - 1
        else:
            if dow_arr[exit_pos] < dow_arr[pos] or dow_arr[exit_pos] > 4:
                # buscar hacia atras la ultima barra valida (viernes o antes
                # de cruzar el fin de semana)
                j = exit_pos
                while j > pos and (dow_arr[j] > 4 or dow_arr[j] < dow_arr[pos]):
                    j -= 1
                exit_pos = j
        exits.iloc[exit_pos] = True

    return entries, exits