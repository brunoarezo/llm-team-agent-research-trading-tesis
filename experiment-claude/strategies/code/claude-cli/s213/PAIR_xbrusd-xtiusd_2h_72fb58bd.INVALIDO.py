import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversion del spread xbrusd-xtiusd condicionada a dislocacion de una sola
# pata por vencimiento de rolo (pairs_mean_reversion)
#
# df_a  -> xbrusd (Brent CFD)
# df_b  -> xtiusd (WTI CFD)
#
# spread = log(close_a) - log(close_b), anclado por el coste fisico de
# transporte Brent-WTI. Se opera SOLO la desviacion de ese spread que viene
# acompanada de una asimetria de actividad entre las dos patas (la firma
# mecanica de un rolo de vencimiento en una sola pierna), no cualquier
# desviacion estadistica del residuo.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "z_n": (20, 200, "int"),        # ventana para media/desv. del spread
    "act_n": (5, 60, "int"),        # ventana para la mediana de volumen (actividad "normal")
    "z_entry": (1.0, 3.0, "float"), # umbral de dislocacion del spread en desv. estandar
    "act_min": (0.2, 2.0, "float"), # umbral minimo de asimetria de actividad entre patas
    "hold_max": (5, 60, "int"),     # barras maximas en posicion antes de forzar salida
}


def _prep(df_a, df_b, z_n, act_n):
    """Alinea ambos marcos por indice comun y calcula las series continuas."""
    common_idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[common_idx]
    b = df_b.loc[common_idx]

    close_a = a["close"].astype(float)
    close_b = b["close"].astype(float)
    vol_a = a["volume"].astype(float)
    vol_b = b["volume"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(z_n, min_periods=z_n).std()

    # guarda numerica: desviacion casi nula -> z indefinido (no operable)
    safe_std = spread_std.where(spread_std > 1e-8, np.nan)
    z = (spread - spread_mean) / safe_std

    # actividad de cada pata: volumen actual vs su propia mediana reciente.
    # una pata "rolando" muestra un salto de actividad que la otra no.
    med_a = vol_a.rolling(act_n, min_periods=act_n).median()
    med_b = vol_b.rolling(act_n, min_periods=act_n).median()

    ratio_a = vol_a / med_a.replace(0, np.nan)
    ratio_b = vol_b / med_b.replace(0, np.nan)

    log_ratio_a = np.log(ratio_a.where(ratio_a > 0, np.nan))
    log_ratio_b = np.log(ratio_b.where(ratio_b > 0, np.nan))

    act = log_ratio_a - log_ratio_b

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "vol_ratio_a": ratio_a,
            "vol_ratio_b": ratio_b,
            "act": act,
            "abs_z": z.abs(),
            "abs_act": act.abs(),
        },
        index=common_idx,
    )
    return out


def indicators(df_a, df_b, z_n, act_n, z_entry, act_min, hold_max):
    return _prep(df_a, df_b, z_n, act_n)


def generate_signals(df_a, df_b, z_n, act_n, z_entry, act_min, hold_max):
    ind = _prep(df_a, df_b, z_n, act_n)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].to_numpy()
    act_vals = ind["act"].to_numpy()

    # umbrales de salida derivados de los de entrada (no son parametros
    # libres nuevos: el spread debe haber revertido gran parte del camino,
    # o la asimetria de actividad haberse normalizado gran parte del camino,
    # antes de considerar terminado el rolo).
    z_exit = 0.35 * z_entry
    act_exit = 0.35 * act_min

    valid = ~np.isnan(z_vals) & ~np.isnan(act_vals)
    raw_long_entry = valid & (z_vals < -z_entry) & (np.abs(act_vals) > act_min)
    raw_short_entry = valid & (z_vals > z_entry) & (np.abs(act_vals) > act_min)

    long_entry = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        pos_start = pos
        zi = z_vals[i]
        ai = act_vals[i]
        z_ok = not np.isnan(zi)
        a_ok = not np.isnan(ai)

        if pos_start == 1:
            bars_held += 1
            cond = (z_ok and zi > -z_exit) or (a_ok and abs(ai) < act_exit) or (bars_held >= hold_max)
            if cond:
                long_exit[i] = True
                pos = 0
                bars_held = 0
        elif pos_start == -1:
            bars_held += 1
            cond = (z_ok and zi < z_exit) or (a_ok and abs(ai) < act_exit) or (bars_held >= hold_max)
            if cond:
                short_exit[i] = True
                pos = 0
                bars_held = 0
        else:
            # plano al inicio de la barra: unica ventana para entrar
            if raw_long_entry[i] and not raw_short_entry[i]:
                long_entry[i] = True
                pos = 1
                bars_held = 0
            elif raw_short_entry[i] and not raw_long_entry[i]:
                short_entry[i] = True
                pos = -1
                bars_held = 0

    entradas_largo = pd.Series(long_entry, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(long_exit, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(short_entry, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(short_exit, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto