import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anclaje_barras": (20, 80, "int"),
    "vol_win": (20, 200, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (10, 100, "int"),
}

_DISP_WIN = 200  # ventana fija para la mediana de régimen de dispersión


def _calcular(df_a, df_b, anclaje_barras, vol_win):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    ratio = np.log(close_a) - np.log(close_b)

    # ancla: valor del ratio hace 'anclaje_barras' barras cerradas (proxy nivel dia previo)
    ancla = ratio.shift(anclaje_barras)
    disloc = ratio - ancla

    # dispersion de los cambios del ratio, solo con barras cerradas hasta la actual
    ratio_diff = ratio.diff()
    vol = ratio_diff.rolling(vol_win).std()
    vol_mediana = vol.rolling(_DISP_WIN).median()

    vol_seguro = vol.replace(0.0, np.nan)
    disloc_norm = disloc / vol_seguro

    filtro_ok = vol > vol_mediana  # NaN -> False de forma natural

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["ancla"] = ancla
    out["disloc"] = disloc
    out["vol"] = vol
    out["vol_mediana"] = vol_mediana
    out["disloc_norm"] = disloc_norm
    out["filtro_ok"] = filtro_ok
    return out


def indicators(df_a, df_b, anclaje_barras, vol_win, k, hold_max):
    df = _calcular(df_a, df_b, anclaje_barras, vol_win)
    df["umbral_k"] = float(k)
    return df


def generate_signals(df_a, df_b, anclaje_barras, vol_win, k, hold_max):
    df = _calcular(df_a, df_b, anclaje_barras, vol_win)
    idx = df.index
    n = len(idx)

    dn_arr = df["disloc_norm"].to_numpy()
    ok_arr = df["filtro_ok"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_trade = 0
    prev_dn = np.nan

    for i in range(n):
        dn = dn_arr[i]
        ok = bool(ok_arr[i])
        dn_valido = not np.isnan(dn)
        just_exited = False

        if posicion != 0:
            barras_en_trade += 1
            cruce_cero = False
            if dn_valido and not np.isnan(prev_dn):
                if posicion == 1 and prev_dn < 0 and dn >= 0:
                    cruce_cero = True
                elif posicion == -1 and prev_dn > 0 and dn <= 0:
                    cruce_cero = True
            vencido = barras_en_trade >= hold_max

            if cruce_cero or vencido:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_trade = 0
                just_exited = True

        if posicion == 0 and not just_exited and dn_valido and ok:
            if dn < -k:
                entradas_largo[i] = True
                posicion = 1
                barras_en_trade = 0
            elif dn > k:
                entradas_corto[i] = True
                posicion = -1
                barras_en_trade = 0

        if dn_valido:
            prev_dn = dn

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto