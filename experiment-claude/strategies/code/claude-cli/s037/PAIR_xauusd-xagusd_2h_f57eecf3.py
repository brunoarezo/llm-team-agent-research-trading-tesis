import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: reversión del spread oro-plata (log XAUUSD - log XAGUSD)
# tras descoordinación de corto plazo, con filtro de régimen de volatilidad
# del propio spread.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # lookback para media/desv. del spread y del filtro de vol.
    "entry_z": (1.0, 3.0, "float"),   # umbral de z-score para entrar
    "exit_z": (0.1, 1.0, "float"),    # umbral de z-score para salir (reversión a la media)
    "vol_cap": (1.2, 4.0, "float"),   # tope de vol. reciente / vol. de largo plazo del spread
    "max_hold": (5, 60, "int"),       # barras máximas en posición antes de salir por tiempo
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, vol_cap, max_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    spread = np.log(close_a) - np.log(close_b)

    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # Volatilidad realizada de corto plazo del spread (fija en 20 barras,
    # tal como especifica la idea) frente a su media de largo plazo, cuya
    # ventana escala con el parámetro `ventana` para no añadir un parámetro
    # libre adicional.
    spread_diff = spread.diff()
    vol_short = spread_diff.rolling(20, min_periods=20).std()

    long_window = max(ventana * 5, 20)
    vol_ref = vol_short.rolling(long_window, min_periods=max(long_window // 2, 20)).mean()

    vol_ratio = vol_short / vol_ref.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "close_a": close_a,
            "close_b": close_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_short": vol_short,
            "vol_ref": vol_ref,
            "vol_ratio": vol_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, vol_cap, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, vol_cap, max_hold)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    zscore = ind["zscore"].to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(len(idx)):
        z = zscore[i]
        vr = vol_ratio[i]
        valid = not (np.isnan(z) or np.isnan(vr))

        if position == 0:
            if valid and vr <= vol_cap:
                if z < -entry_z:
                    position = 1
                    entry_bar = i
                    entradas_largo.iloc[i] = True
                elif z > entry_z:
                    position = -1
                    entry_bar = i
                    entradas_corto.iloc[i] = True
        elif position == 1:
            held = i - entry_bar
            revert = valid and (z >= -exit_z)
            timed_out = held >= max_hold
            if revert or timed_out:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            held = i - entry_bar
            revert = valid and (z <= exit_z)
            timed_out = held >= max_hold
            if revert or timed_out:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto