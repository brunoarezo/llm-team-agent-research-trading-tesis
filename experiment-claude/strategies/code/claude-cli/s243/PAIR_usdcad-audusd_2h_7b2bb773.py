import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    """
    df_a = usdcad, df_b = audusd.

    Construye el 'spread del bloque de materias primas': el retorno
    logarítmico acumulado de cada par sobre `lookback` barras, con el
    signo de usdcad invertido para que ambas series midan lo mismo
    ('apetito por materias primas'): sube cuando el CAD/AUD se fortalece.
    El spread es la diferencia entre ambos apetitos (energía vs metales)
    y se z-scorea sobre la misma ventana `lookback`.

    entry_z y exit_z no cambian el cálculo del z-score en sí, pero se
    exponen como columnas de referencia (umbrales) porque son parte del
    contrato de parámetros y sirven para inspeccionar visualmente el
    disparo de señales. hold_max se usa en generate_signals para el
    control temporal de la salida (no es un valor continuo del spread).
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    cum_ret_a = log_ret_a.rolling(lookback).sum()
    cum_ret_b = log_ret_b.rolling(lookback).sum()

    # usdcad invertido: sube cuando el CAD se fortalece (bloque energía)
    risk_a = -cum_ret_a
    # audusd tal cual: sube cuando el AUD se fortalece (bloque metales/China)
    risk_b = cum_ret_b

    spread = risk_a - risk_b
    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # barras con datos válidos (no NaN) dentro de la ventana, para cada pata
    valid_count_a = log_ret_a.rolling(lookback).count()
    valid_count_b = log_ret_b.rolling(lookback).count()

    out = pd.DataFrame(index=df_a.index)
    out["risk_a"] = risk_a
    out["risk_b"] = risk_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["valid_count_a"] = valid_count_a
    out["valid_count_b"] = valid_count_b
    out["entry_threshold"] = float(entry_z)
    out["exit_threshold"] = float(exit_z)

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max)

    idx = ind.index
    z = ind["zscore"].values
    valid_a = ind["valid_count_a"].values
    valid_b = ind["valid_count_b"].values
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        z_ok = not np.isnan(zi)
        has_min_data = z_ok and (valid_a[i] >= lookback) and (valid_b[i] >= lookback)

        if position == 0:
            # Solo se evalúan entradas cuando no hay posición abierta,
            # así entrada y salida nunca coinciden en la misma barra.
            if has_min_data and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif has_min_data and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = z_ok and (abs(zi) < exit_z)
            timed_out = bars_in_pos >= hold_max

            if position == 1 and (reverted or timed_out):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (reverted or timed_out):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto