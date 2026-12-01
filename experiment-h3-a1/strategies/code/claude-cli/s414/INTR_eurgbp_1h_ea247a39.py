import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 18, "int"),
    "hora_inicio_europa": (5, 11, "int"),
    "umbral_sigma": (0.2, 2.5, "float"),
    "vol_ventana": (10, 80, "int"),
    "hold_barras": (1, 6, "int"),
}


def _segment_info(df, hora_entrada, hora_inicio_europa, vol_ventana):
    """
    Calcula, por sesion diaria, el retorno del tramo europeo cerrado
    (desde la barra previa a hora_inicio_europa hasta la barra previa a
    hora_entrada, ambas ya cerradas) y su volatilidad historica, usando
    SOLO sesiones estrictamente anteriores (shift(1) sobre la serie diaria).
    El resultado solo se expone en la barra de entrada de cada dia; en el
    resto de las barras queda en NaN para no filtrar informacion futura
    hacia timestamps anteriores dentro del mismo dia.
    """
    close = df["close"]
    hour = df.index.hour
    date_s = pd.Series(df.index.normalize(), index=df.index)

    start_hour = (hora_inicio_europa - 1) % 24
    end_hour = (hora_entrada - 1) % 24
    entry_hour = hora_entrada % 24

    start_vals = close.where(hour == start_hour)
    end_vals = close.where(hour == end_hour)

    # primer valor no-nulo de cada dia (groupby first/last ignoran NaN)
    start_per_day = start_vals.groupby(date_s).first()
    end_per_day = end_vals.groupby(date_s).first()

    seg_ret_per_day = (end_per_day / start_per_day) - 1.0

    # volatilidad del tramo calculada SOLO con sesiones previas (shift(1))
    min_p = max(5, vol_ventana // 2)
    seg_vol_per_day = (
        seg_ret_per_day.rolling(vol_ventana, min_periods=min_p).std().shift(1)
    )

    entry_hour_mask = hour == entry_hour

    seg_ret_mapped = date_s.map(seg_ret_per_day)
    seg_vol_mapped = date_s.map(seg_vol_per_day)

    seg_ret_full = pd.Series(np.nan, index=df.index)
    seg_vol_full = pd.Series(np.nan, index=df.index)

    seg_ret_full[entry_hour_mask] = seg_ret_mapped[entry_hour_mask]
    seg_vol_full[entry_hour_mask] = seg_vol_mapped[entry_hour_mask]

    return seg_ret_full, seg_vol_full, entry_hour_mask


def indicators(df, hora_entrada, hora_inicio_europa, umbral_sigma, vol_ventana, hold_barras):
    seg_ret_full, seg_vol_full, _ = _segment_info(
        df, hora_entrada, hora_inicio_europa, vol_ventana
    )

    umbral_abs = umbral_sigma * seg_vol_full

    out = pd.DataFrame(
        {
            "retorno_tramo_europa": seg_ret_full,
            "vol_tramo_europa": seg_vol_full,
            "umbral_abs": umbral_abs,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_inicio_europa, umbral_sigma, vol_ventana, hold_barras):
    ind = indicators(
        df, hora_entrada, hora_inicio_europa, umbral_sigma, vol_ventana, hold_barras
    )
    seg_ret = ind["retorno_tramo_europa"]
    umbral_abs = ind["umbral_abs"]

    cond = (
        seg_ret.notna()
        & umbral_abs.notna()
        & (seg_ret < 0.0)
        & (seg_ret.abs() > umbral_abs)
    )

    entries = pd.Series(False, index=df.index)
    entries[cond] = True

    exits = pd.Series(False, index=df.index)

    date_s = pd.Series(df.index.normalize(), index=df.index)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    last_pos_per_day = pos.groupby(date_s).max()

    entry_positions = pos[entries].to_numpy()
    entry_dates = date_s[entries].to_numpy()

    for p, d in zip(entry_positions, entry_dates):
        last_p = last_pos_per_day.loc[d]
        exit_p = min(p + hold_barras, last_p)
        exits.iloc[exit_p] = True

    return entries, exits