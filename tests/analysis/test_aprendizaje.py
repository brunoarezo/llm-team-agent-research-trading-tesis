"""Las cuatro métricas con las que se mide si la memoria v2 aprende
(decisions/0152)."""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from team_agent.agents.terreno import Celda, MapaTerreno
from team_agent.analysis.aprendizaje import (
    Bloque, MotivosInformativos, admision_de_reglas, envios_de_la_sesion, fisher,
    motivos_informativos, pendiente, reparto_por_tipo_de_celda, tasa_por_bloque, tipo_de_celda)
from team_agent.persistence.db import apply_schema
from team_agent.persistence.team_memory_io import guardar_cierre_memoria
from team_agent.schemas.memory import DesignRule


def _base():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    apply_schema(conn)
    return conn


def _envio(conn, sid, session_num, status="VETOED", param_space="{}", veto_reason=None,
           con_validacion=False, team="claude-cli", veto_scope=None):
    symbol, timeframe = sid.split("_")[1:3]
    conn.execute(
        "INSERT INTO strategies (id, idea_id, team, session_num, name, symbol, timeframe,"
        " status, code_file, param_space, best_params, created_at, veto_reason, veto_scope,"
        " config_sha)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (sid, "i", team, session_num, "n", symbol, timeframe, status, "f.py", param_space,
         "{}", "2026-01-01", veto_reason, veto_scope, "sha"))
    if con_validacion:
        conn.execute("INSERT INTO validation_reports (id, strategy_id, created_at, config_sha)"
                     " VALUES (?,?,?,?)", (f"v_{sid}", sid, "2026-01-01", "sha"))
    conn.commit()


class TestTipoDeCelda:
    MAPA = MapaTerreno("claude-cli", 9, (
        Celda("tendencia", "4h", "xauusd", 30, 3, 5, 12, 10),
        Celda("pares", "30min", "par:fx/fx", 15, 0, 3, 6, 6),
        Celda("ruptura", "1h", "ndx", 7, 0, 2, 3, 2),
        Celda("primas", "2h", "sp500", 3, 0, 1, 1, 1)))

    @pytest.mark.parametrize("celda, tipo", [
        (("tendencia", "4h", "xauusd"), "con_base"),
        (("pares", "30min", "par:fx/fx"), "esteril_conocida"),
        (("ruptura", "1h", "ndx"), "resto"),
        (("primas", "2h", "sp500"), "sin_explorar"),
        (("volatilidad", "15min", "gdaxi"), "sin_explorar"),
    ])
    def test_clasifica(self, celda, tipo):
        assert tipo_de_celda(self.MAPA, *celda) == tipo


class TestRepartoPorTipoDeCelda:
    def test_cada_sesion_se_mide_contra_el_mapa_que_vio(self):
        """La sesión 2 ve una aprobada en tendencia 4h xauusd de la sesión 1: su
        envío ahí cuenta como `con_base`. El de la sesión 1 no la veía."""
        conn = _base()
        _envio(conn, "TREN_xauusd_4h_a", 1, status="ACTIVE")
        _envio(conn, "TREN_xauusd_4h_b", 2)
        _envio(conn, "TREN_xauusd_4h_c", 2)
        _envio(conn, "MEAN_eurusd_1h_d", 2)
        r1, r2 = reparto_por_tipo_de_celda(conn, "claude-cli", [1, 2])
        assert r1.conteos == {"con_base": 0, "esteril_conocida": 0, "sin_explorar": 1, "resto": 0}
        assert r2.conteos == {"con_base": 2, "esteril_conocida": 0, "sin_explorar": 1, "resto": 0}
        assert r2.envios == 3
        assert r2.celda_mas_usada == ("tendencia", "4h", "xauusd")
        assert r2.concentracion == pytest.approx(2 / 3)

    def test_la_base_de_la_semilla_cuenta(self):
        conn = _base()
        _envio(conn, "TREN_xauusd_4h_a", 1, team="claude-mesa")
        base = MapaTerreno("claude-cli", 233, (Celda("tendencia", "4h", "xauusd", 40, 4, 1, 1, 34),))
        [r] = reparto_por_tipo_de_celda(conn, "claude-mesa", [1], base=base)
        assert r.conteos["con_base"] == 1

    def test_los_ids_anomalos_no_cuentan(self):
        conn = _base()
        conn.execute(
            "INSERT INTO strategies (id, idea_id, team, session_num, name, symbol, timeframe,"
            " status, code_file, created_at, config_sha) VALUES ('GAP__xauusd_4h_z','i',"
            "'claude-cli',1,'n','','xauusd','VETOED','f.py','2026-01-01','sha')")
        conn.commit()
        assert envios_de_la_sesion(conn, "claude-cli", 1) == []


class TestCurva:
    FILAS = [(n, 20, a) for n, a in zip(range(1, 25), [0, 1, 0, 1, 1, 1, 0, 1, 1, 2,
                                                        1, 2, 1, 2, 2, 1, 2, 2, 3, 2,
                                                        3, 3, 2, 3])]

    def test_bloques_de_diez(self):
        b = tasa_por_bloque(self.FILAS)
        assert [(x.desde, x.hasta, x.ideas) for x in b] == [(1, 10, 200), (11, 20, 200), (21, 24, 80)]
        assert b[0] == Bloque(1, 10, 200, 8)
        assert b[0].tasa == pytest.approx(8 / 200)

    def test_pendiente_positiva(self):
        p = pendiente(self.FILAS)
        assert p.n == 24 and p.rho > 0.7 and p.p < 0.01

    def test_con_menos_de_tres_sesiones_no_hay_pendiente(self):
        assert pendiente(self.FILAS[:2]).rho is None

    def test_una_curva_constante_no_tiene_pendiente(self):
        assert pendiente([(n, 20, 1) for n in range(1, 6)]).rho is None

    def test_fisher(self):
        p, odds = fisher([(1, 100, 10)], [(1, 100, 2)])
        assert p < 0.05 and odds > 1


class TestAdmisionDeReglas:
    def test_suma_los_sidecars_del_brazo(self, tmp_path):
        r = DesignRule(kind="sterile", pattern="x", scope={"timeframe": "4h"}, session_added=1)
        for s, modo, adm, des in ((1, "v2", [r], [(r, "dormida")]), (2, "v2", [r, r], [(r, "neta")]),
                                  (3, "completa", [], [])):
            guardar_cierre_memoria(tmp_path, "claude-cli", s, SimpleNamespace(
                propuestas=[r, r, r], admitidas=adm, desalojadas=des,
                dormidas_vigentes=0, reglas_en_memoria=40), modo_memoria=modo, terreno=None)
        a = admision_de_reglas(tmp_path, "claude-cli", memory_mode="v2")
        assert (a.sesiones, a.propuestas, a.admitidas) == (2, 6, 3)
        assert (a.desalojadas_dormida, a.desalojadas_neta) == (1, 1)
        assert a.tasa == pytest.approx(0.5)
        assert admision_de_reglas(tmp_path, "claude-cli").sesiones == 3


class TestMotivosInformativos:
    """Fix round 1 (revisión de Task 11): `motivos_informativos` mezclaba
    poblaciones. Coder/optimizador pasan el motivo entero por construcción de
    la etapa (nunca pueden ocultar nada), así que medir "informativos" sobre
    TODAS las no aprobadas se mueve con la mezcla de etapas, no con cuánto
    esconde el saneado. La población donde el saneado puede realmente ocultar
    algo es la que pasó por un gate con `veto_scope` (Risk Manager o el gate
    de costes del ajuste, 0143): ahí se mide completo/parcial/oculto."""

    def test_poblacion_de_gate_separada_de_todas_las_no_aprobadas(self):
        conn = _base()
        # Coder, sin veto_scope: informativo por construcción de la etapa,
        # pero no es población de gate.
        _envio(conn, "MEAN_eurusd_1h_a", 1, veto_reason="código inválido: SyntaxError")
        # Gate, completo: el único fragmento es visible.
        _envio(conn, "MEAN_eurusd_1h_b", 1, con_validacion=True,
               veto_reason="código inválido: algo", veto_scope='{"timeframe": "1h"}')
        # Gate, parcial: un fragmento visible y el resto oculto.
        _envio(conn, "MEAN_eurusd_1h_c", 1, con_validacion=True,
               veto_reason="no opera lo suficiente; algo nuevo turbio",
               veto_scope='{"timeframe": "1h"}')
        # Gate, oculto entero: nada del motivo casa con la lista blanca.
        _envio(conn, "MEAN_eurusd_1h_d", 1, con_validacion=True,
               veto_reason="no supera el monkey test (p=0.52)",
               veto_scope='{"timeframe": "1h"}')
        _envio(conn, "MEAN_eurusd_1h_e", 1, status="ACTIVE")  # aprobada: no cuenta
        _envio(conn, "MEAN_eurusd_1h_f", 5, veto_reason="código inválido: NameError")  # fuera de rango
        r = motivos_informativos(conn, "claude-cli", hasta_sesion=4)
        assert isinstance(r, MotivosInformativos)
        # a, b informativas (completas); c parcial sigue siendo "informativa" en
        # el sentido amplio (dice algo más que OCULTO); d oculta entera.
        assert r.todas == (3, 4)
        assert (r.gate_total, r.gate_completo, r.gate_parcial, r.gate_oculto) == (3, 1, 1, 1)

    def test_risk_manager_consultado_oculta_aunque_el_texto_case_con_la_lista_blanca(self):
        """H6 (decisions/0152): `texto_libre` manda incluso si el texto libre
        del modelo repite de pasada una marca de la lista blanca."""
        conn = _base()
        _envio(conn, "MEAN_eurusd_1h_a", 1, con_validacion=True,
               veto_reason="código inválido: el modelo opina que compila igual",
               veto_scope='{"timeframe": "1h"}')
        conn.execute("UPDATE validation_reports SET risk_manager_consulted = 1"
                     " WHERE strategy_id = 'MEAN_eurusd_1h_a'")
        conn.commit()
        r = motivos_informativos(conn, "claude-cli")
        assert r.todas == (0, 1)
        assert (r.gate_total, r.gate_oculto) == (1, 1)
