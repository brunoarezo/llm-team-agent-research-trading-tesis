import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "max_bars": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, stop_z, max_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0, np.nan)

    # Detector de hueco de fin de semana: gap grande en el tiempo entre barras
    # consecutivas (mercado FX cerrado sábado/domingo). Marca las 2 barras
    # siguientes al hueco para filtrar entradas espurias.
    idx = spread.index
    time_diff = idx.to_series().diff()
    normal_gap = time_diff.median()
    is_weekend_gap = time_diff > (normal_gap * 1.5)

    bars_since_gap = pd.Series(np.nan, index=idx)
    counter = np.inf
    values = []
    for gap in is_weekend_gap.values:
        if gap:
            counter = 0
        else:
            counter += 1
        values.append(counter)
    bars_since_gap = pd.Series(values, index=idx)
    post_gap_filter = bars_since_gap < 2

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["post_gap_filter"] = post_gap_filter
    return out


def generate_signals(df_a, df_b, ventana, entry_z, stop_z, max_bars):
    ind = indicators(df_a, df_b, ventana, entry_z, stop_z, max_bars)
    z = ind["z"]
    post_gap_filter = ind["post_gap_filter"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    filtro_vals = post_gap_filter.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if not filtro_vals[i]:
                if zi < -entry_z:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= 0 or zi < -stop_z or bars_in_pos >= max_bars:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= 0 or zi > stop_z or bars_in_pos >= max_bars:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto