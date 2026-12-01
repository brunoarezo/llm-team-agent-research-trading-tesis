import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "vol_max": (1.2, 4.0, "float"),
}


def _residual(df_a, df_b):
    # log(eurjpy) - log(usdjpy) -> residuo equivalente a eurusd implícito
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ma_n, z_in, z_out, hold_max, vol_max):
    residuo = _residual(df_a, df_b)

    media = residuo.rolling(ma_n, min_periods=ma_n).mean()
    desv = residuo.rolling(ma_n, min_periods=ma_n).std(ddof=0)

    z = (residuo - media) / desv.replace(0, np.nan)

    # mediana de largo plazo de la propia desviación, expansiva y causal
    desv_mediana_larga = desv.expanding(min_periods=ma_n).median()
    vol_ratio = desv / desv_mediana_larga.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "residuo": residuo,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_ratio": vol_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ma_n, z_in, z_out, hold_max, vol_max):
    ind = indicators(df_a, df_b, ma_n, z_in, z_out, hold_max, vol_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna()
    filtro_vol = vol_ratio.notna() & (vol_ratio <= vol_max)
    # si el filtro de volatilidad no puede evaluarse (sin historial suficiente),
    # no bloquea la entrada por sí solo salvo que haya dato y exceda el límite
    filtro_ok = (~vol_ratio.notna()) | filtro_vol

    z_vals = z.values
    filtro_vals = filtro_ok.values
    valid_vals = valid.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if filtro_vals[i] and zi < -z_in:
                posicion = 1
                barras_en_pos = 0
                ent_l[i] = True
            elif filtro_vals[i] and zi > z_in:
                posicion = -1
                barras_en_pos = 0
                ent_c[i] = True
        else:
            barras_en_pos += 1
            salir = (abs(zi) < z_out) or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto