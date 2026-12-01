import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_fijacion": (2, 6, "int"),
    "k_ventana": (1, 3, "int"),
    "n_norm": (20, 120, "int"),
    "k_disloc": (1.0, 3.5, "float"),
    "hold_bars": (2, 8, "int"),
}


def _spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana_fijacion, k_ventana, n_norm, k_disloc, hold_bars):
    idx = df_a.index

    s = _spread(df_a, df_b)
    s = s.reindex(idx)

    # Desplazamiento del spread durante la ventana de fijación:
    # diferencia entre el spread actual y el de k_ventana barras atrás.
    d = s - s.shift(k_ventana)

    # Marca de "barra de fijación": aproximamos la hora de la fijación de
    # Londres como la barra cuya hora local cae dentro de una ventana
    # estrecha alrededor de las 16:00, con ancho ventana_fijacion horas
    # (parámetro), centrada en las 16:00. Solo se opera en esa barra.
    hour = idx.hour
    half = ventana_fijacion / 2.0
    hora_objetivo = 16.0
    en_fijacion = (hour >= math.floor(hora_objetivo - half)) & (
        hour <= math.floor(hora_objetivo + half - 1)
    )
    en_fijacion = pd.Series(en_fijacion, index=idx)

    # Desviación histórica del desplazamiento d, calculada SOLO con datos
    # pasados (rolling causal, sin center=True), sobre n_norm observaciones.
    desv_d = d.rolling(window=n_norm, min_periods=n_norm).std()
    desv_d_shift = desv_d.shift(1)  # solo información hasta la barra anterior

    umbral_barato = -k_disloc * desv_d_shift
    umbral_caro = k_disloc * desv_d_shift

    df = pd.DataFrame(
        {
            "spread": s,
            "desplazamiento": d,
            "desv_desplazamiento": desv_d_shift,
            "en_fijacion": en_fijacion,
            "umbral_barato": umbral_barato,
            "umbral_caro": umbral_caro,
        },
        index=idx,
    )
    return df


def generate_signals(df_a, df_b, ventana_fijacion, k_ventana, n_norm, k_disloc, hold_bars):
    ind = indicators(df_a, df_b, ventana_fijacion, k_ventana, n_norm, k_disloc, hold_bars)
    idx = ind.index
    n = len(idx)

    d = ind["desplazamiento"]
    en_fijacion = ind["en_fijacion"]
    umbral_barato = ind["umbral_barato"]
    umbral_caro = ind["umbral_caro"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d.to_numpy()
    umbral_barato_vals = umbral_barato.to_numpy()
    umbral_caro_vals = umbral_caro.to_numpy()
    fijacion_vals = en_fijacion.to_numpy()

    valid = (
        ~np.isnan(d_vals)
        & ~np.isnan(umbral_barato_vals)
        & ~np.isnan(umbral_caro_vals)
    )

    # Candidatas de entrada: solo en la barra de fijación, usando datos
    # disponibles hasta esa misma barra cerrada (d y umbrales ya son causales).
    cand_barato = fijacion_vals & valid & (d_vals < umbral_barato_vals)
    cand_caro = fijacion_vals & valid & (d_vals > umbral_caro_vals)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0
    entry_d = np.nan

    for i in range(n):
        if not valid[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        di = d_vals[i]

        if posicion == 0:
            # Solo se puede entrar en la barra de fijación, y de forma
            # mutuamente excluyente (barato y caro no pueden darse a la vez
            # porque umbral_barato < 0 < umbral_caro).
            if cand_barato[i] and not cand_caro[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
                entry_d = di
            elif cand_caro[i] and not cand_barato[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
                entry_d = di
        else:
            barras_en_pos += 1
            desv_i = umbral_caro_vals[i] / k_disloc if k_disloc != 0 else np.nan
            # k_stop: se reutiliza k_disloc como referencia de escala para el
            # stop de "la dislocación no era flujo sino informacion": se sale
            # si el desplazamiento se aleja k_disloc desviaciones ADICIONALES
            # respecto al punto de entrada.
            stop_dist = k_disloc * desv_i if not np.isnan(desv_i) else np.nan

            salir = False
            if barras_en_pos >= hold_bars:
                salir = True
            if posicion == 1:
                if di > 0:
                    salir = True
                if not np.isnan(stop_dist) and (entry_d - di) > stop_dist:
                    salir = True
            else:
                if di < 0:
                    salir = True
                if not np.isnan(stop_dist) and (di - entry_d) > stop_dist:
                    salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                entry_d = np.nan

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto