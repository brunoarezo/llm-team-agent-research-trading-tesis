import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (10, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (24, 300, "int"),
}


def indicators(df_a, df_b, z_len, z_entry, z_exit, hold_max):
    """
    df_a = usdchf, df_b = usdcad.
    Log-spread = log(usdchf) - log(usdcad), y su z-score sobre ventana z_len,
    calculado solo con información hasta la barra actual (rolling causal).
    z_entry, z_exit y hold_max se declaran aquí para cumplir el contrato de
    firmas idénticas entre indicators y generate_signals; se usan en la
    lógica de señales.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    spread_mean = log_spread.rolling(window=z_len, min_periods=z_len).mean()
    spread_std = log_spread.rolling(window=z_len, min_periods=z_len).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)

    zscore = (log_spread - spread_mean) / spread_std_safe

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        }
    )
    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, hold_max):
    """
    Largo del spread (largo usdchf / corto usdcad) cuando z < -z_entry.
    Corto del spread (corto usdchf / largo usdcad) cuando z > +z_entry.
    Salida por convergencia (|z| < z_exit) o por tiempo máximo en posición
    (hold_max barras desde la entrada). Máquina de estados causal: en cada
    barra solo se puede abrir si no hay posición y solo se puede cerrar si
    ya existe una, por lo que las cuatro series son mutuamente excluyentes.
    """
    ind = indicators(df_a, df_b, z_len, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            converged = abs(zi) < z_exit
            timed_out = bars_in_pos >= hold_max

            if position == 1 and (converged or timed_out):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (converged or timed_out):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto