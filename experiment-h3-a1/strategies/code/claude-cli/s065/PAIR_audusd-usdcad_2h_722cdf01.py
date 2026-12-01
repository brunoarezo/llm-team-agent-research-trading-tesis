import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 150, "int"),
    "vol_ventana": (50, 300, "int"),
}


def _preparar(df_a, df_b, ventana, vol_ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # audusd cotiza AUD por USD, usdcad cotiza CAD por USD (invertida).
    # Sumar los logaritmos cancela el componente común del dólar y deja
    # como residuo la diferencia entre el complejo materias primas de
    # Australia y el de Canadá.
    log_spread = log_a + log_b

    media = log_spread.rolling(ventana, min_periods=ventana).mean()
    std = log_spread.rolling(ventana, min_periods=ventana).std()
    z = (log_spread - media) / std

    std_mediana = std.rolling(vol_ventana, min_periods=vol_ventana).median()
    filtro_vol = std > std_mediana

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_mediana"] = std_mediana
    out["filtro_vol"] = filtro_vol
    return out


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_ventana):
    return _preparar(df_a, df_b, ventana, vol_ventana)


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_ventana):
    ind = _preparar(df_a, df_b, ventana, vol_ventana)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.to_numpy()
    vf_vals = filtro_vol.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        vf = vf_vals[i]

        if pd.isna(zi) or (not isinstance(vf, (bool, np.bool_)) and pd.isna(vf)):
            continue

        if position == 0:
            if bool(vf) and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif bool(vf) and zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if abs(zi) < z_salida or bars_in_trade >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(zi) < z_salida or bars_in_trade >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto