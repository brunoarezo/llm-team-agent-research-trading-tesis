import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Reversión del spread NDX-SP500 condicionada a dispersión de
# volatilidad realizada entre las dos patas.
#
# df_a -> ndx (pata "rápida", más concentrada en megacaps)
# df_b -> sp500 (pata "lenta", más diversificada)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "z_win": (10, 120, "int"),      # ventana para z-score del spread y para la vol. realizada
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada del z-score
    "z_out": (0.1, 1.5, "float"),   # umbral de salida del z-score (banda neutra)
    "disp_min": (1.0, 3.0, "float"),# ratio mínimo vol_realizada(ndx)/vol_realizada(sp500)
    "hold_max": (10, 150, "int"),   # barras máximas en posición antes de forzar salida
}


def indicators(df_a, df_b, z_win, z_in, z_out, disp_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(z_win).mean()
    spread_std = spread.rolling(z_win).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(z_win).std()
    vol_b = ret_b.rolling(z_win).std()
    vol_ratio = vol_a / vol_b.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_a": vol_a,
            "vol_b": vol_b,
            "vol_ratio": vol_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, disp_min, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, disp_min, hold_max)
    idx = ind.index

    z = ind["zscore"].to_numpy()
    vr = ind["vol_ratio"].to_numpy()

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread (long a / short b), -1 = corto spread
    bars_in_pos = 0

    for t in range(n):
        zt = z[t]
        vrt = vr[t]

        if np.isnan(zt) or np.isnan(vrt):
            if position != 0:
                bars_in_pos += 1
            continue

        disp_ok = vrt > disp_min

        if position == 0:
            if (zt < -z_in) and disp_ok:
                entries_long[t] = True
                position = 1
                bars_in_pos = 0
            elif (zt > z_in) and disp_ok:
                entries_short[t] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (zt >= -z_out) or (bars_in_pos >= hold_max):
                exits_long[t] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (zt <= z_out) or (bars_in_pos >= hold_max):
                exits_short[t] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short