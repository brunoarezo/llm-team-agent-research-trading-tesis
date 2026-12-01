import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "umbral_z": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_mult": (0.5, 2.0, "float"),
}


def _compute(df_a, df_b, ventana, umbral_z, hold_max, vol_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Spread puro eur/aud tras cancelar el factor comun yen (mismo denominador)
    s = log_a - log_b
    spread_mean = s.rolling(ventana, min_periods=ventana).mean()
    spread_std = s.rolling(ventana, min_periods=ventana).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)
    z = (s - spread_mean) / spread_std_safe

    # Regimen de volatilidad del yen comun: retornos de la media de ambas log-series
    avg_log = (log_a + log_b) / 2.0
    ret_common = avg_log.diff()
    vol = ret_common.rolling(ventana, min_periods=ventana).std()
    vol_median = vol.rolling(ventana * 5, min_periods=ventana * 5).median()
    quiet = (vol <= vol_median * vol_mult).fillna(False)

    # Signo del z-score y duracion de la racha actual (solo pasado/presente)
    sign = np.sign(z).fillna(0.0)
    change = sign.ne(sign.shift(1))
    streak_id = change.cumsum()
    streak_len = sign.groupby(streak_id).cumcount() + 1

    prev_sign = sign.shift(1)
    cross_up = (prev_sign < 0) & (sign >= 0)
    cross_down = (prev_sign > 0) & (sign <= 0)

    hold_long = (sign < 0) & (streak_len >= hold_max) & (~cross_down)
    hold_short = (sign > 0) & (streak_len >= hold_max) & (~cross_up)

    exit_long = (cross_up | hold_long).fillna(False)
    exit_short = (cross_down | hold_short).fillna(False)
    exit_short = exit_short & (~exit_long)

    raw_entry_long = ((z <= -umbral_z) & quiet).fillna(False)
    raw_entry_short = ((z >= umbral_z) & quiet).fillna(False)

    entry_long = raw_entry_long & (~exit_long) & (~exit_short)
    entry_short = raw_entry_short & (~exit_long) & (~exit_short) & (~entry_long)

    return {
        "s": s,
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "z": z,
        "vol": vol,
        "vol_median": vol_median,
        "quiet": quiet,
        "streak_len": streak_len,
        "entry_long": entry_long.astype(bool),
        "exit_long": exit_long.astype(bool),
        "entry_short": entry_short.astype(bool),
        "exit_short": exit_short.astype(bool),
    }


def indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_mult):
    r = _compute(df_a, df_b, ventana, umbral_z, hold_max, vol_mult)
    return pd.DataFrame(
        {
            "spread": r["s"],
            "spread_mean": r["spread_mean"],
            "spread_std": r["spread_std"],
            "z": r["z"],
            "vol_yen": r["vol"],
            "vol_yen_mediana": r["vol_median"],
            "regimen_tranquilo": r["quiet"],
            "racha_signo": r["streak_len"],
        },
        index=df_a.index,
    )


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, vol_mult):
    r = _compute(df_a, df_b, ventana, umbral_z, hold_max, vol_mult)
    entradas_largo = r["entry_long"]
    salidas_largo = r["exit_long"]
    entradas_corto = r["entry_short"]
    salidas_corto = r["exit_short"]
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto