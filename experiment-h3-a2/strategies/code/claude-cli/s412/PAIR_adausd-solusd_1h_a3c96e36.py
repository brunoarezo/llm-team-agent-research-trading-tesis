import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (3, 30, "int"),
    "vol_win": (20, 200, "int"),
    "umbral_d": (1.0, 3.5, "float"),
    "hold_max": (6, 60, "int"),
}


def _d_series(df_a, df_b, n_ret, vol_win):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(n_ret)
    r_b = log_b - log_b.shift(n_ret)

    ret1_a = log_a.diff()
    ret1_b = log_b.diff()

    s_a = ret1_a.rolling(vol_win).std()
    s_b = ret1_b.rolling(vol_win).std()

    norm_a = r_a / s_a
    norm_b = r_b / s_b

    d = norm_a - norm_b

    return d, norm_a, norm_b, s_a, s_b


def indicators(df_a, df_b, n_ret, vol_win, umbral_d, hold_max):
    d, norm_a, norm_b, s_a, s_b = _d_series(df_a, df_b, n_ret, vol_win)

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["s_a"] = s_a
    out["s_b"] = s_b
    out["d"] = d
    out["umbral_d"] = umbral_d
    out["cola_corte"] = 4.0 * umbral_d
    return out


def generate_signals(df_a, df_b, n_ret, vol_win, umbral_d, hold_max):
    d, _, _, _, _ = _d_series(df_a, df_b, n_ret, vol_win)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cola = 4.0 * umbral_d
    d_vals = d.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    for t in range(n):
        dt = d_vals[t]

        if np.isnan(dt):
            if estado != 0:
                barras_en_posicion += 1
            continue

        if estado == 0:
            # Buscar entrada (usamos barra t cerrada; la posicion se asume desde t+1 por el motor)
            if dt <= -umbral_d and abs(dt) < cola:
                entradas_largo.iloc[t] = True
                estado = 1
                barras_en_posicion = 0
            elif dt >= umbral_d and abs(dt) < cola:
                entradas_corto.iloc[t] = True
                estado = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if estado == 1:
                # largo: entramos con d muy negativo, converge cuando cruza cero (dt >= 0)
                if dt >= 0:
                    salir = True
                elif dt <= -cola:
                    # corte de cola: la dislocacion se profundiza en vez de converger
                    salir = True
                elif barras_en_posicion >= hold_max:
                    salir = True

                if salir:
                    salidas_largo.iloc[t] = True
                    estado = 0
                    barras_en_posicion = 0

            elif estado == -1:
                # corto: entramos con d muy positivo, converge cuando cruza cero (dt <= 0)
                if dt <= 0:
                    salir = True
                elif dt >= cola:
                    salir = True
                elif barras_en_posicion >= hold_max:
                    salir = True

                if salir:
                    salidas_corto.iloc[t] = True
                    estado = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto