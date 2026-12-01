import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),
    "n_z": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.0, "float"),
    "max_barras": (10, 120, "int"),
}


def _spread_stats(df_a, df_b, n_ma, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=n_ma, min_periods=n_ma).mean()
    desvio_ma = spread.rolling(window=n_ma, min_periods=n_ma).std()

    diff = spread - media
    std_z = diff.rolling(window=n_z, min_periods=n_z).std()
    z = diff / std_z.replace(0.0, np.nan)

    ret_spread = spread.diff()
    vol_real = ret_spread.rolling(window=n_ma, min_periods=n_ma).std()
    vol_pct = vol_real.rolling(window=n_ma, min_periods=n_ma).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    return spread, media, desvio_ma, z, vol_real, vol_pct


def indicators(df_a, df_b, n_ma, n_z, z_ent, z_sal, max_barras):
    spread, media, desvio_ma, z, vol_real, vol_pct = _spread_stats(
        df_a, df_b, n_ma, n_z
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_movil"] = media
    out["desvio_movil"] = desvio_ma
    out["z_score"] = z
    out["vol_realizada"] = vol_real
    out["vol_percentil"] = vol_pct
    return out


def generate_signals(df_a, df_b, n_ma, n_z, z_ent, z_sal, max_barras):
    spread, media, desvio_ma, z, vol_real, vol_pct = _spread_stats(
        df_a, df_b, n_ma, n_z
    )

    valido = z.notna() & vol_pct.notna()
    filtro_vol = vol_pct <= 0.5

    entradas_largo = valido & filtro_vol & (z < -z_ent)
    entradas_corto = valido & filtro_vol & (z > z_ent)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    entrada_largo_arr = entradas_largo.to_numpy()
    entrada_corto_arr = entradas_corto.to_numpy()
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            zi_valida = not np.isnan(zi)
            cerrar = (zi_valida and abs(zi) < z_sal) or (barras_en_pos >= max_barras)
            if cerrar:
                sal_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            zi_valida = not np.isnan(zi)
            cerrar = (zi_valida and abs(zi) < z_sal) or (barras_en_pos >= max_barras)
            if cerrar:
                sal_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entrada_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entrada_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo = entradas_largo & (~pd.Series(sal_largo_arr, index=df_a.index))
    entradas_corto = entradas_corto & (~pd.Series(sal_corto_arr, index=df_a.index))

    salidas_largo = pd.Series(sal_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(sal_corto_arr, index=df_a.index)

    solapan = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & (~solapan)
    entradas_corto = entradas_corto & (~solapan)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto