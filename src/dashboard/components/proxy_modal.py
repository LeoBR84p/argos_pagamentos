"""Modal de configuracao de proxy/AWS na sidebar."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from paths import PROJ_DIR, SRC_DIR  # noqa: E402

from dashboard.components.log_viewer import read_tail_text  # noqa: E402
from dashboard.orchestrator import terminate_pid  # noqa: E402
from paths import GENERAL_LOG_PATH  # noqa: E402


def apply_proxy(user_id: str, senha: str) -> bool:
    """Aplica proxy chamando src/proxy.py via subprocess passando credenciais por stdin."""
    if not user_id or not senha:
        return False
    proxy_script = SRC_DIR / "proxy.py"
    if not proxy_script.exists():
        return False
    try:
        proc = subprocess.run(
            [sys.executable, str(proxy_script), "--user", user_id],
            input=senha,
            cwd=str(PROJ_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        return proc.returncode == 0
    except Exception:
        return False


def render_sidebar(st: Any, state: dict[str, Any] | None = None) -> None:
    """Renderiza sidebar em estilo torre de controle com status operacional."""
    _ = state
    with st.sidebar:
        st.markdown(
            """
            <div class="argos-sidebar-brand">
              <div class="argos-brand-row">
                <div class="argos-radar-icon"></div>
                <h3>ARGOS</h3>
              </div>
              <p>TORRE DE CONTROLE</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="argos-sidebar-nav-title">Navegacao</div>', unsafe_allow_html=True)
        nav_items = ["Main", "Setup Page", "ETL Page", "Training Page", "Drift Page", "Scoring Page"]
        active = st.session_state.get("argos_nav", "Main")
        selected_index = nav_items.index(active) if active in nav_items else 0

        st.radio(
            "Navegacao",
            options=nav_items,
            index=selected_index,
            key="argos_nav",
            label_visibility="collapsed",
        )

        st.markdown('<div class="argos-sidebar-control-title">Controle</div>', unsafe_allow_html=True)
        running_pid = st.session_state.get("running_pid") if hasattr(st, "session_state") else None
        running_script = st.session_state.get("running_script") if hasattr(st, "session_state") else None

        status_text = "Sistema operacional"
        detail_text = "Nenhum processo em execucao"
        if running_pid:
            status_text = "Sistema ativo"
            detail_text = f"Em execucao: {running_script} (PID {running_pid})"

        st.markdown(
            f"""
            <div class="argos-control-box">
              <div class="argos-control-status">
                <span class="argos-pulse"></span>
                <strong>{status_text}</strong>
              </div>
              <small>{detail_text}</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

        running_pid = st.session_state.get("running_pid") if hasattr(st, "session_state") else None
        if running_pid:
            if st.button("Cancelar processo em execucao", key="sidebar_cancel"):
                ok, msg = terminate_pid(int(running_pid))
                if ok:
                    st.success(msg)
                    st.session_state.pop("running_pid", None)
                    st.session_state.pop("running_script", None)
                else:
                    st.error(msg)

        if st.button("Ver logs do sistema", key="sidebar_logs", use_container_width=True):
            st.session_state["show_sidebar_logs"] = not st.session_state.get("show_sidebar_logs", False)

        if st.session_state.get("show_sidebar_logs", False):
            st.code(read_tail_text(GENERAL_LOG_PATH, lines=15), language="text")

        with st.expander("Proxy / AWS", expanded=False):
            user_id = st.text_input("User ID", key="proxy_user")
            senha = st.text_input("Senha", type="password", key="proxy_pwd")
            if st.button("Aplicar proxy", key="apply_proxy"):
                ok = apply_proxy(user_id, senha)
                if ok:
                    st.success("Proxy aplicado para esta sessao.")
                else:
                    st.error("Falha ao aplicar proxy. Confira credenciais.")
                st.session_state["proxy_pwd"] = ""
