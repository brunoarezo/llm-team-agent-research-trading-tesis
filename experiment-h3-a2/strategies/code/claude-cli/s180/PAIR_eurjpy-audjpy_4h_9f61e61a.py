import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),        # ventana para media/desviación del log-spread
    "entry_z": (1.0, 3.0, "float"),      # umbral de z-score para abrir posición
    "exit_z": (0.1, 1.5, "float"),       # umbral de z-score para cerrar por reversión
    "hold_max": (5, 60, "int"),          # barras máximas en posición antes de forzar salida
    "disloc_ratio": (1.1, 3.0, "float"), # cuánto debe dominar una pata sobre la otra para validar la entrada
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, disloc_ratio):
    """
    df_a = eurjpy, df_b = audjpy.
    Devuelve el log-spread, su media/desviación móviles, el z-score y los
    retornos de 3 barras de cada pata (usados para detectar la dislocación
    de una sola pata). Todo calculado solo con información hasta la barra
    actual.
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(lookback, min_periods=lookback).mean()
    desviacion = spread.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (spread - media) / desviacion

    # retorno de cada pata en las últimas 3 barras cerradas (sin mirar al futuro)
    ret_a_3 = df_a["close"].pct_change(3)
    ret_b_3 = df_b["close"].pct_change(3)

    abs_ret_a = ret_a_3.abs()
    abs_ret_b = ret_b_3.abs()

    # dominancia relativa de cada pata en el movimiento reciente
    disloc_a_dominante = abs_ret_a > (disloc_ratio * abs_ret_b)
    disloc_b_dominante = abs_ret_b > (disloc_ratio * abs_ret_a)

    df = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "ret_a_3": ret_a_3,
            "ret_b_3": ret_b_3,
            "disloc_a_dominante": disloc_a_dominante.astype(float),
            "disloc_b_dominante": disloc_b_dominante.astype(float),
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, disloc_ratio):
    """
    Largo del spread (eurjpy - audjpy) cuando z < -entry_z y la caída viene
    dominada por una sola pata; corto del spread cuando z > +entry_z bajo la
    condición simétrica. Se cierra por reversión (|z| < exit_z) o al agotar
    hold_max barras desde la apertura, lo que ocurra antes.

    Se recorre barra a barra manteniendo un estado de posición interno
    (0 / largo / corto) porque la salida por tiempo máximo (hold_max)
    necesita contar barras desde la propia entrada, algo que no se puede
    expresar como una condición puntual sin usar información futura.
    """
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, disloc_ratio)

    z = ind["z"]
    abs_ret_a = ind["ret_a_3"].abs()
    abs_ret_b = ind["ret_b_3"].abs()

    disloc_valida = (abs_ret_a > (disloc_ratio * abs_ret_b)) | (
        abs_ret_b > (disloc_ratio * abs_ret_a)
    )

    long_cond = (z < -entry_z) & disloc_valida
    short_cond = (z > entry_z) & disloc_valida
    exit_cond = z.abs() < exit_z

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    long_vals = long_cond.to_numpy()
    short_vals = short_cond.to_numpy()
    exit_vals = exit_cond.to_numpy()

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if state == 0:
            if bool(long_vals[i]):
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif bool(short_vals[i]):
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if bool(exit_vals[i]) or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if bool(exit_vals[i]) or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto