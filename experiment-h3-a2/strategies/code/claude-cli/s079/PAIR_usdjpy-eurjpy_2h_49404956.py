import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 400, "int"),        # lookback largo para media/desv del spread (idea: ~250)
    "entry_z": (1.0, 3.0, "float"),      # umbral de entrada en desviaciones estandar
    "exit_z": (0.1, 1.0, "float"),       # umbral de salida (reversion al centro)
    "hold_max": (10, 60, "int"),         # barras maximas en posicion (barras de 2h)
    "impulso_barras": (2, 6, "int"),     # ventana corta para comparar el impulso reciente de cada pata
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, impulso_barras):
    # df_a = usdjpy, df_b = eurjpy
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv

    # impulso reciente de cada pata (causal, solo barras pasadas cerradas)
    ret_a_impulso = close_a.pct_change(impulso_barras)
    ret_b_impulso = close_b.pct_change(impulso_barras)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "ret_a_impulso": ret_a_impulso,
            "ret_b_impulso": ret_b_impulso,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, impulso_barras):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, impulso_barras)

    idx = ind.index
    n = len(idx)

    z = ind["z"]
    ret_a = ind["ret_a_impulso"]
    ret_b = ind["ret_b_impulso"]

    valid = z.notna() & ret_a.notna() & ret_b.notna() & ind["desv"].notna() & (ind["desv"] > 0)

    # la dislocacion la causa la pata eurjpy (b) domina el movimiento reciente
    b_domina = ret_b.abs() > ret_a.abs()
    # dislocacion causada por la pata usdjpy (a) domina el movimiento reciente (simetrico)
    a_domina = ret_a.abs() > ret_b.abs()

    cond_barato = valid & (z < -entry_z) & b_domina   # entrar largo el spread (comprar a / vender b)
    cond_caro = valid & (z > entry_z) & a_domina       # entrar corto el spread (vender a / comprar b)

    # arrays nuevos y "writable" -> evita el error de asignacion sobre vistas read-only
    z_vals = z.to_numpy(copy=True)
    valid_vals = valid.to_numpy(copy=True)
    cond_barato_vals = cond_barato.to_numpy(copy=True)
    cond_caro_vals = cond_caro.to_numpy(copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if position == 0:
            if valid_vals[i] and cond_barato_vals[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif valid_vals[i] and cond_caro_vals[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = False
            if valid_vals[i] and not np.isnan(zi) and abs(zi) < exit_z:
                salir = True
            if bars_in_pos >= hold_max:
                salir = True
            if salir:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto