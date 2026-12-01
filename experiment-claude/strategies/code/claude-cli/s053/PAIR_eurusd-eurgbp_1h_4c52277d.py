import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "vol_mult": (0.5, 2.0, "float"),
}


def _prep(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    spread = np.log(a["close"]) - np.log(b["close"])
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - media) / desviacion

    vol = (a["volume"].astype(float) + b["volume"].astype(float)) / 2.0
    vol_media = vol.rolling(window=ventana, min_periods=ventana).mean()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "volumen": vol,
            "volumen_media": vol_media,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_z=None, z_in=None, z_out=None, hold_max=None, vol_mult=None):
    return _prep(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, vol_mult):
    data = _prep(df_a, df_b, ventana)
    idx = data.index
    n = len(idx)

    zscore = data["zscore"]
    prev_z = zscore.shift(1)
    vol_ok_series = data["volumen"] > (data["volumen_media"] * vol_mult)

    cross_down = ((prev_z >= -z_in) & (zscore < -z_in)).to_numpy(dtype=bool, copy=True)
    cross_up = ((prev_z <= z_in) & (zscore > z_in)).to_numpy(dtype=bool, copy=True)
    vol_ok = vol_ok_series.fillna(False).to_numpy(dtype=bool, copy=True)
    z_vals = zscore.to_numpy(dtype=float, copy=True)
    z_valid = ~np.isnan(z_vals) & ~np.isnan(prev_z.to_numpy(dtype=float, copy=True))

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0
    entrada_idx = -1

    for i in range(n):
        if not z_valid[i]:
            continue

        z_i = z_vals[i]

        if estado == 0:
            if cross_down[i] and vol_ok[i]:
                entradas_largo[i] = True
                estado = 1
                entrada_idx = i
            elif cross_up[i] and vol_ok[i]:
                entradas_corto[i] = True
                estado = -1
                entrada_idx = i
        elif estado == 1:
            barras = i - entrada_idx
            if abs(z_i) < z_out or barras >= hold_max:
                salidas_largo[i] = True
                estado = 0
                entrada_idx = -1
        elif estado == -1:
            barras = i - entrada_idx
            if abs(z_i) < z_out or barras >= hold_max:
                salidas_corto[i] = True
                estado = 0
                entrada_idx = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto