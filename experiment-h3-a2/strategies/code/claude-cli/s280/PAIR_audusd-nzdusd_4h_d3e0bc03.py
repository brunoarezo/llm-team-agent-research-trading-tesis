import pandas as pd
import numpy as np

# Ventana fija (en barras) para medir el retorno de "una sola pata" que
# delata el flujo idiosincrático. No es un parámetro libre porque su efecto
# ya queda cubierto por z_entrada/disloc_mult/hold_max y así nos mantenemos
# dentro del límite de 5 parámetros.
N_DISLOC = 4

PARAM_SPACE = {
    "n_ancla": (50, 300, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "disloc_mult": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_ancla, z_entrada, z_salida, disloc_mult, hold_max):
    ratio = df_a["close"] / df_b["close"]

    media = ratio.rolling(window=n_ancla, min_periods=n_ancla).mean()
    desviacion = ratio.rolling(window=n_ancla, min_periods=n_ancla).std()
    z = (ratio - media) / desviacion

    ret_a = df_a["close"].pct_change(N_DISLOC)
    ret_b = df_b["close"].pct_change(N_DISLOC)

    # >0 indica que la pata correspondiente se movió más que
    # disloc_mult veces lo que se movió la otra (dislocación de una sola pata).
    dislocacion_b = ret_b.abs() - disloc_mult * ret_a.abs()
    dislocacion_a = ret_a.abs() - disloc_mult * ret_b.abs()

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "ret_a": ret_a,
            "ret_b": ret_b,
            "dislocacion_a": dislocacion_a,
            "dislocacion_b": dislocacion_b,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_ancla, z_entrada, z_salida, disloc_mult, hold_max):
    ind = indicators(df_a, df_b, n_ancla, z_entrada, z_salida, disloc_mult, hold_max)

    z = ind["z"].to_numpy()
    dislocacion_a = ind["dislocacion_a"].to_numpy()
    dislocacion_b = ind["dislocacion_b"].to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z[i]
        da = dislocacion_a[i]
        db = dislocacion_b[i]

        if np.isnan(zi) or np.isnan(da) or np.isnan(db):
            continue

        if position == 0:
            if zi < -z_entrada and db > 0.0:
                entradas_largo[i] = True
                position = 1
                bars_in_trade = 0
            elif zi > z_entrada and da > 0.0:
                entradas_corto[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if abs(zi) < z_salida or bars_in_trade >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if abs(zi) < z_salida or bars_in_trade >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_trade = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )