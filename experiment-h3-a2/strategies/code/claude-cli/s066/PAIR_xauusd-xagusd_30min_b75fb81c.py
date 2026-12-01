import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversion del spread intradia oro/plata (XAUUSD vs XAGUSD) ancorado
# al cierre del dia anterior. La ratio log(oro)-log(plata) puede tender
# durante meses; en vez de revertir la ratio hacia una media rolling (no
# estacionaria), se revierte la desviacion "d" de la ratio respecto de su
# propio valor en la ultima barra cerrada de la jornada anterior. Esa
# desviacion intradiaria si es estacionaria y la produce la plata,
# menos liquida, sobrerreaccionando a los mismos flujos que mueven el oro.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # barras para la desv. tipica de d (excluyendo la barra actual)
    "umbral_entrada": (1.0, 3.0, "float"),  # multiplo de sigma_d para disparar entrada
    "hold_max": (5, 60, "int"),         # barras maximas en posicion (30min c/u)
}


def _compute_core(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # Alinear indices por si acaso (sin usar informacion futura, solo interseccion)
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    ratio = np.log(close_a) - np.log(close_b)
    ratio = pd.Series(ratio.to_numpy(copy=True), index=idx, name="ratio")

    # Deteccion causal de "primera barra del dia" usando solo la barra actual
    # y la barra inmediatamente anterior (sin shift(-1), sin mirar al futuro).
    day_vals = np.asarray(idx.date, dtype=object)
    day_shifted = np.empty(len(day_vals), dtype=object)
    if len(day_vals) > 0:
        day_shifted[1:] = day_vals[:-1]
        day_shifted[0] = None
    new_day_arr = np.empty(len(day_vals), dtype=bool)
    for i in range(len(day_vals)):
        new_day_arr[i] = (day_shifted[i] is not None) and (day_vals[i] != day_shifted[i])
    new_day = pd.Series(new_day_arr, index=idx, name="new_day")

    # Referencia_dia: valor de Ratio en la ultima barra cerrada del dia anterior,
    # propagado hacia adelante (ffill, no bfill) durante toda la jornada actual.
    last_ratio_prev_bar = ratio.shift(1)
    ref_raw = last_ratio_prev_bar.where(new_day)
    reference_dia = ref_raw.ffill()

    d = ratio - reference_dia

    # sigma_d excluye la barra actual: se calcula sobre d desplazada un periodo.
    d_prev = d.shift(1)
    sigma_d = d_prev.rolling(window=ventana, min_periods=ventana).std()

    core = pd.DataFrame(
        {
            "ratio": ratio,
            "reference_dia": reference_dia,
            "d": d,
            "sigma_d": sigma_d,
            "new_day": new_day,
        },
        index=idx,
    )
    return core


def indicators(df_a, df_b, ventana, umbral_entrada, hold_max):
    core = _compute_core(df_a, df_b, ventana)

    sigma_safe = core["sigma_d"].replace(0, np.nan)
    z = core["d"] / sigma_safe

    out = pd.DataFrame(index=core.index)
    out["ratio"] = core["ratio"]
    out["reference_dia"] = core["reference_dia"]
    out["d"] = core["d"]
    out["sigma_d"] = core["sigma_d"]
    out["z"] = z
    out["umbral_superior"] = umbral_entrada * core["sigma_d"]
    out["umbral_inferior"] = -umbral_entrada * core["sigma_d"]
    out["new_day"] = core["new_day"]
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, hold_max):
    core = _compute_core(df_a, df_b, ventana)
    idx = core.index
    n = len(idx)

    d_vals = core["d"].to_numpy(copy=True)
    sigma_vals = core["sigma_d"].to_numpy(copy=True)
    new_day_vals = core["new_day"].to_numpy(copy=True)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        dv = float(d_vals[i])
        sv = float(sigma_vals[i])
        nd = bool(new_day_vals[i])
        valid = not (math.isnan(dv) or math.isnan(sv))
        exited = False

        if position != 0:
            bars_held += 1
            do_exit = False

            if nd:
                # Reanclaje del dia: no se lleva posicion a la referencia nueva
                do_exit = True
            elif bars_held >= hold_max:
                do_exit = True
            elif i > 0:
                prev_d = float(d_vals[i - 1])
                if not math.isnan(prev_d):
                    if position == 1 and prev_d < 0.0 and dv >= 0.0:
                        do_exit = True
                    elif position == -1 and prev_d > 0.0 and dv <= 0.0:
                        do_exit = True

            if do_exit:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_held = 0
                exited = True

        if position == 0 and not exited and valid and sv > 0.0:
            umbral = umbral_entrada * sv
            if dv < -umbral:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif dv > umbral:
                entradas_corto[i] = True
                position = -1
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto