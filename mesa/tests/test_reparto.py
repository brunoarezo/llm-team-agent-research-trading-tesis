"""El reparto del presupuesto por el mapa de terreno (decisions/0155)."""
import re
from types import SimpleNamespace

import pytest

from mesa.agentes import PALABRAS_PROHIBIDAS
from mesa.reparto import (Cuotas, celda_de_idea, clasificar, cuotas, estado_del_reparto,
                          texto_para_el_lider)
from team_agent.agents.terreno import Celda, MapaTerreno, OrigenFundido
from team_agent.schemas.memory import TeamMemory
from team_agent.schemas.strategy import StrategyIdea


def _idea(type_="mean_reversion", instruments=("xauusd",), timeframe="1h"):
    return StrategyIdea(name="n", source="self-generated", type=type_, rationale="r",
                        entry_condition="e", exit_condition="x", instruments=list(instruments),
                        timeframe=timeframe, risk_profile="moderate", regime_fit=[], param_hints={})


MAPA = MapaTerreno("claude-mesa", 40, (
    Celda("tendencia", "4h", "xauusd", 12, 3, 2, 3, 4),     # con base
    Celda("tendencia", "4h", "ndx", 2, 0, 1, 1, 0),         # con base por la marginal
    Celda("tendencia", "4h", "sp500", 5, 0, 1, 2, 2),       # saturada aunque la marginal tenga base
    Celda("pares", "2h", "par:fx/fx", 31, 0, 5, 10, 16),    # saturada
    Celda("reversion", "1h", "eurusd", 2, 0, 1, 1, 0),      # libre
    Celda("ruptura", "30min", "gbpusd", 6, 0, 2, 2, 2),     # marginal ruptura 30min: 11 sin ninguna
    Celda("ruptura", "30min", "eurusd", 5, 0, 2, 2, 1),
))


class TestCuotas:
    def test_presupuesto_completo(self):
        assert cuotas(23) == Cuotas(23, 8, 5, 2, 4, 2)

    def test_humo(self):
        assert cuotas(6) == Cuotas(6, 2, 1, 1, 2, 2)


class TestCeldaDeIdea:
    def test_instrumento_suelto(self):
        assert celda_de_idea(_idea()) == ("reversion", "1h", "xauusd")

    def test_par_por_clase_de_activo(self):
        assert celda_de_idea(_idea("pairs_trading", ("GBPUSD", "eurusd"), "4h")) == (
            "pares", "4h", "par:fx/fx")

    def test_el_prefijo_se_corta_como_en_el_id(self):
        """`gap_fade` da el id GAP__..., y el mapa toma lo que va antes del primer _."""
        assert celda_de_idea(_idea("gap_fade"))[0] == "intradia"

    def test_un_tipo_que_es_nombre_de_familia(self):
        assert celda_de_idea(_idea("tendencia", ("ndx",), "4h")) == ("tendencia", "4h", "ndx")

    def test_timeframe_en_minusculas(self):
        assert celda_de_idea(_idea(timeframe="1H"))[1] == "1h"


class TestMismaCeldaQueElVecindario:
    """Lo que ve quien propone (consultar_vecindario) y lo que cuenta el reparto
    tienen que ser la misma celda: si no, el plan habla de un mapa y el
    laboratorio cobra por otro."""

    MAPA_V = MapaTerreno("claude-mesa", 3, (
        Celda("pares", "4h", "par:fx/fx", 5, 1, 1, 1, 2),
        Celda("pares", "2h", "par:idx/met", 3, 0, 1, 1, 1),
        Celda("tendencia", "4h", "ndx", 4, 1, 1, 1, 1),
        Celda("reversion", "1h", "xauusd", 6, 0, 2, 2, 2),
        Celda("intradia", "30min", "gdaxi", 2, 0, 1, 1, 0),
    ))

    @pytest.mark.parametrize("tipo, instrumentos, simbolo, tf", [
        ("pairs_trading", ("gbpusd", "eurusd"), "gbpusd-eurusd", "4h"),
        ("pairs_trading", ("eurusd", "GBPUSD"), "GBPUSD-eurusd", "4h"),
        ("spread", ("xauusd", "ndx"), "ndx-xauusd", "2h"),
        ("tendencia", ("ndx",), "ndx", "4h"),
        ("trend_following", ("NDX",), "NDX", "4H"),
        ("mean_reversion", ("xauusd",), "xauusd", "1h"),
        ("gap_fade", ("gdaxi",), "gdaxi", "30min"),
    ])
    def test_misma_celda(self, tipo, instrumentos, simbolo, tf):
        from mesa.herramientas import consultar_vecindario

        ctx = SimpleNamespace(terreno=self.MAPA_V, modo_memoria="v2",
                              memory=TeamMemory(team_name="claude-mesa"))
        v = consultar_vecindario(ctx, simbolo, tf, tipo)
        assert v.disponible and v.celda is not None
        vista = (v.celda.familia, v.celda.timeframe, v.celda.instrumento)
        assert vista == celda_de_idea(_idea(tipo, instrumentos, tf))


class TestCategorias:
    @pytest.mark.parametrize("clave, categoria", [
        (("tendencia", "4h", "xauusd"), "con_base"),
        (("tendencia", "4h", "ndx"), "con_base"),
        (("tendencia", "4h", "sp500"), "saturada"),
        (("pares", "2h", "par:fx/fx"), "saturada"),
        (("reversion", "1h", "eurusd"), "libre"),
        (("ruptura", "30min", "usdjpy"), "saturada"),       # celda nueva en marginal estéril
        (("volatilidad", "2h", "gdaxi"), "nueva"),
        (("tendencia", "4h", "gdaxi"), "con_base"),          # nueva, pero su marginal tiene base
    ])
    def test_categoria(self, clave, categoria):
        assert clasificar(MAPA).categoria(clave) == categoria

    @pytest.mark.parametrize("celdas, clave, categoria", [
        ((), ("otros", "1h", "eurusd"), "libre"),                                   # sin envíos
        ((Celda("otros", "1h", "xauusd", 2, 1, 0, 0, 1),), ("otros", "1h", "eurusd"), "libre"),
        ((Celda("otros", "1h", "eurusd", 2, 1, 0, 0, 1),), ("otros", "1h", "eurusd"), "libre"),
        ((Celda("otros", "1h", "xauusd", 12, 0, 4, 4, 4),), ("otros", "1h", "eurusd"), "libre"),
        ((Celda("otros", "1h", "eurusd", 4, 0, 2, 1, 1),), ("otros", "1h", "eurusd"), "saturada"),
    ])
    def test_otros_nunca_es_nueva(self, celdas, clave, categoria):
        """Un `type` inventado cae en "otros": no puede servir para llenar el mínimo de nuevas."""
        assert clasificar(MapaTerreno("claude-mesa", 3, celdas)).categoria(clave) == categoria

    def test_un_type_inventado_no_cae_en_nueva(self):
        clave = celda_de_idea(_idea("zzz_inventado", ("eurusd",), "1h"))
        assert clave[0] == "otros"
        assert clasificar(MAPA).categoria(clave) == "libre"

    def test_en_frio(self):
        frio = MapaTerreno("claude-mesa", 0, (Celda("pares", "2h", "par:fx/fx", 3, 0, 1, 1, 1),))
        assert clasificar(frio).en_frio is True
        assert clasificar(MAPA).en_frio is False
        assert clasificar(MapaTerreno("claude-mesa", 0, ())).en_frio is True


class TestTextoParaElLider:
    def test_dice_las_cuotas_y_las_celdas(self):
        t = texto_para_el_lider(MAPA, cuotas(23), clasificar(MAPA))
        assert "PLAN DE REPARTO" in t
        assert "al menos 8" in t and "al menos 5" in t and "como máximo 2" in t
        assert "no más de 4 envíos" in t and "celda_saturada" in t and "iteracion_de" in t
        assert "tendencia 4h xauusd: 3 de 12" in t
        assert "pares 2h par:fx/fx: 31" in t

    def test_define_nuevas_por_la_familia_y_saturada_por_la_celda(self):
        t = texto_para_el_lider(MAPA, cuotas(23), clasificar(MAPA))
        assert ("celdas sin ningún envío cuya familia en ese timeframe no tiene ni aprobadas "
                "ni saturación") in t
        assert ("una celda con 4 o más envíos sin aprobadas es saturada aunque su familia "
                "tenga base") in t

    def test_solo_enteros_y_sin_palabras_prohibidas(self):
        t = texto_para_el_lider(MAPA, cuotas(23), clasificar(MAPA))
        assert re.search(r"\d[.,]\d", t) is None
        for p in PALABRAS_PROHIBIDAS:
            assert p not in t.lower()

    def test_no_dice_hasta_la_sesion(self):
        t = texto_para_el_lider(MAPA, cuotas(23), clasificar(MAPA))
        assert "hasta la sesión" not in t

    def test_mapa_fundido_nombra_las_dos_partes(self):
        from dataclasses import replace

        fundido = replace(MAPA, fundido=OrigenFundido("claude", 40, 3))
        t = texto_para_el_lider(fundido, cuotas(23), clasificar(fundido))
        assert "hasta la sesión" not in t
        assert "equipo de control hasta su sesión 40" in t
        assert "sesiones propias hasta la 3" in t
        sin_propias = replace(MAPA, fundido=OrigenFundido("claude", 40, 0))
        assert "todavía sin sesiones propias" in texto_para_el_lider(
            sin_propias, cuotas(23), clasificar(sin_propias))

    def test_lista_las_familias_por_timeframe_saturadas(self):
        """Un par familia × timeframe con 10 o más envíos y ninguna aprobada satura
        todas sus celdas, también las nunca probadas: el Líder tiene que verlo
        entero, no solo las 10 celdas más cargadas."""
        mapa = MapaTerreno("claude-mesa", 40, MAPA.celdas + (
            Celda("otros", "1h", "eurusd", 14, 0, 4, 5, 5),          # "otros" no se lista
            Celda("volatilidad", "4h", "gdaxi", 9, 0, 3, 3, 3),      # 9: no satura
        ))
        t = texto_para_el_lider(mapa, cuotas(23), clasificar(mapa))
        assert "FAMILIA × TIMEFRAME SATURADAS (envíos, ninguna aprobada):" in t
        bloque = t.split("FAMILIA × TIMEFRAME SATURADAS (envíos, ninguna aprobada):")[1]
        bloque = bloque.split("CELDAS SATURADAS")[0]
        assert "  pares 2h: 31" in bloque and "  ruptura 30min: 11" in bloque
        assert "otros" not in bloque and "volatilidad" not in bloque
        assert "tendencia" not in bloque                            # tiene aprobadas
        assert re.search(r"\d[.,]\d", t) is None

    def test_lista_todas_las_familias_saturadas_aunque_sean_muchas(self):
        familias = ("tendencia", "reversion", "ruptura", "volatilidad", "pares", "intradia")
        tfs = ("30min", "1h", "2h")
        mapa = MapaTerreno("claude-mesa", 40, tuple(
            Celda(f, tf, "eurusd", 10, 0, 3, 3, 4) for f in familias for tf in tfs))
        t = texto_para_el_lider(mapa, cuotas(23), clasificar(mapa))
        bloque = t.split("FAMILIA × TIMEFRAME SATURADAS")[1].split("CELDAS SATURADAS")[0]
        assert sum(1 for l in bloque.splitlines() if l.startswith("  ")) == 18

    def test_sin_familias_saturadas_no_hay_bloque(self):
        mapa = MapaTerreno("claude-mesa", 40, MAPA.celdas[:3])
        assert "FAMILIA × TIMEFRAME SATURADAS" not in texto_para_el_lider(
            mapa, cuotas(23), clasificar(mapa))

    def test_en_frio_lo_dice(self):
        frio = MapaTerreno("claude-mesa", 0, ())
        t = texto_para_el_lider(frio, cuotas(23), clasificar(frio))
        assert "no hay celdas con base" in t and "pasan a libre" in t
        assert "CELDAS CON BASE" not in t


class TestEstadoDelReparto:
    def test_cuenta_por_categoria_y_por_celda(self):
        enviadas = [(("tendencia", "4h", "xauusd"), "con_base")] * 2 + [
            (("volatilidad", "2h", "gdaxi"), "nueva")]
        t = estado_del_reparto(enviadas, cuotas(23))
        assert "con base 2 (mínimo 8)" in t and "nuevas 1 (mínimo 5)" in t
        assert "saturadas 0 (máximo 2)" in t
        assert "tendencia 4h xauusd 2" in t

    def test_sin_envios(self):
        assert estado_del_reparto([], cuotas(6)) == "Todavía no hay envíos en esta sesión."
