from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.ai_optimizer import get_optimization_stats, optimize_all, wrap_without_ai
from src.chunker import build_chunks
from src.exporter import to_json, to_markdown, to_plain_text
from src.excel_parser import is_excel_file, parse_excel
from src.pdf_parser import is_scanned_pdf, parse_pdf
from src.preprocessor import get_stats, preprocess
from src.token_counter import (
    CLAUDE_MODELS,
    OPENAI_MODELS,
    TokenReport,
    build_reports,
)
from utils.helpers import (
    format_number,
    get_anthropic_client,
    get_lmstudio_client,
    list_lmstudio_models,
    truncate_text,
)

load_dotenv()

# ─── Page config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Otimização de arquivos para redução de Tokens LLM",
    page_icon="📄",
    layout="wide",
)

# ─── Session state initialisation ───────────────────────────────────────────

_STATE_DEFAULTS = {
    "page_data": None,
    "cleaned_pages": None,
    "chunks": None,
    "optimized_chunks": None,
    "token_reports": None,
    "processing_done": False,
    "filename": "",
    "preproc_stats": None,
    "ai_stats": None,
    "lmstudio_models": [],
}

for key, default in _STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configurações")

    st.subheader("Contagem de Tokens")
    openai_target = st.selectbox("Modelo OpenAI (contagem)", OPENAI_MODELS, index=0)
    claude_target = st.selectbox("Modelo Claude (contagem)", CLAUDE_MODELS, index=0)

    st.divider()
    st.subheader("Otimizações Estruturais")
    opt_headers = st.toggle("Remover cabeçalhos/rodapés", value=True)
    opt_irrelevant = st.toggle("Remover páginas irrelevantes (capa, índice, bibliografia)", value=True)
    opt_whitespace = st.toggle("Limpar espaços em branco", value=True)

    st.divider()
    st.subheader("Compressão por IA")
    use_ai = st.toggle(
        "Ativar compressão AI",
        value=False,
        help="Comprime semanticamente cada chunk. Pode reduzir 40-60% adicionais.",
    )

    # Provider selection and model config
    ai_provider = "claude"
    compression_model = "claude-haiku-4-5"
    lmstudio_url = "http://localhost:1234/v1"

    if use_ai:
        ai_provider = st.radio(
            "Provedor",
            options=["claude", "lmstudio"],
            format_func=lambda x: "☁️ Claude (nuvem)" if x == "claude" else "🖥️ LM Studio (local)",
            horizontal=True,
        )

        if ai_provider == "claude":
            compression_model = st.selectbox(
                "Modelo Claude",
                options=["claude-haiku-4-5", "claude-sonnet-4-6"],
                index=0,
                help="Haiku é mais rápido e barato; Sonnet produz compressão de maior qualidade.",
            )
            api_configured = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
            if not api_configured:
                st.warning(
                    "Variável `ANTHROPIC_API_KEY` não configurada. "
                    "A compressão será desativada.",
                    icon="⚠️",
                )
                use_ai = False

        else:  # lmstudio
            lmstudio_url = st.text_input(
                "URL do servidor LM Studio",
                value="http://localhost:1234/v1",
                help="Endereço base da API local. Padrão do LM Studio: http://localhost:1234/v1",
            )
            col_btn, col_status = st.columns([1, 2])
            with col_btn:
                load_models = st.button("🔄 Carregar modelos", use_container_width=True)
            if load_models:
                with st.spinner("Conectando..."):
                    found = list_lmstudio_models(lmstudio_url)
                    st.session_state["lmstudio_models"] = found
                if found:
                    with col_status:
                        st.success(f"{len(found)} modelo(s)", icon="✅")
                else:
                    with col_status:
                        st.error("Servidor inacessível", icon="🔴")

            available_models = st.session_state["lmstudio_models"]
            if available_models:
                compression_model = st.selectbox("Modelo local", options=available_models)
            else:
                compression_model = st.text_input(
                    "Modelo local (nome manual)",
                    value="",
                    placeholder="ex: lmstudio-community/Meta-Llama-3-8B-Instruct",
                    help="Clique em 'Carregar modelos' ou digite o nome do modelo carregado no LM Studio.",
                )
                if not compression_model.strip():
                    st.info("Carregue os modelos ou insira o nome manualmente.", icon="ℹ️")
                    use_ai = False

        st.divider()
        chunk_size = st.slider("Tamanho do chunk (tokens)", 400, 2000, 800, step=100)
        overlap = st.slider("Overlap (frases)", 0, 5, 2)
        respect_headings = st.toggle("Respeitar títulos como fronteiras de chunk", value=True)
    else:
        chunk_size = 800
        overlap = 2
        respect_headings = True

# ─── Main area ────────────────────────────────────────────────────────────────

st.title("📄 Conversor Arquivos → Otimizador de Tokens para LLMs")
st.caption(
    "Reduza o custo de tokens ao usar documentos com LLMs: remove ruído estrutural e "
    "comprime semanticamente o conteúdo. Suporta PDF, Excel (.xlsx/.xls) e CSV."
)

tab_upload, tab_process, tab_export = st.tabs(
    ["1️⃣ Upload & Configurar", "2️⃣ Processar & Otimizar", "3️⃣ Exportar & Estatísticas"]
)

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload & Configure
# ════════════════════════════════════════════════════════════════════════════

with tab_upload:
    col_upload, col_preview = st.columns([1, 1], gap="large")

    with col_upload:
        st.subheader("Arquivo")
        uploaded = st.file_uploader(
            "Selecione um arquivo",
            type=["pdf", "xlsx", "xls", "csv"],
            help="PDF, planilha Excel (.xlsx/.xls) ou arquivo CSV.",
        )

        if uploaded is not None:
            file_bytes = uploaded.read()
            filename = uploaded.name
            st.session_state["filename"] = filename

            if is_excel_file(filename):
                with st.spinner("Lendo planilha..."):
                    page_data = parse_excel(file_bytes, filename)
                    st.session_state["page_data"] = page_data
                valid = [p for p in page_data if not p.is_irrelevant]
                empty = len(page_data) - len(valid)
                msg = f"**{len(valid)} aba(s)** carregada(s)"
                if empty:
                    msg += f" ({empty} aba(s) vazias ignoradas)"
                st.success(msg, icon="✅")
            else:
                with st.spinner("Lendo estrutura do PDF..."):
                    page_data = parse_pdf(file_bytes)
                    st.session_state["page_data"] = page_data
                if is_scanned_pdf(page_data):
                    st.error(
                        "Este PDF parece ser escaneado (apenas imagens). "
                        "OCR não é suportado — o texto pode estar vazio.",
                        icon="🚫",
                    )
                else:
                    st.success(
                        f"PDF carregado: **{len(page_data)} páginas** detectadas.",
                        icon="✅",
                    )

    with col_preview:
        if st.session_state["page_data"]:
            first_page = next(
                (p for p in st.session_state["page_data"] if not p.is_irrelevant),
                None,
            )
            if first_page:
                # Excel/CSV: preview table markdown; PDF: preview raw text
                preview_text = (
                    first_page.tables_md[0]
                    if first_page.tables_md and not first_page.raw_text.strip()
                    else first_page.raw_text
                )
                label = "Prévia (primeira aba)" if is_excel_file(st.session_state["filename"]) else "Prévia (página 1)"
                st.subheader(label)
                st.text_area(
                    "Conteúdo extraído (primeiros 800 chars)",
                    value=truncate_text(preview_text, 800),
                    height=300,
                    disabled=True,
                )
            else:
                st.info("Nenhum conteúdo extraído.")

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Process & Optimize
# ════════════════════════════════════════════════════════════════════════════

with tab_process:
    if st.session_state["page_data"] is None:
        st.info("Faça o upload de um arquivo na aba anterior para começar.")
    else:
        if st.button("🚀 Iniciar Processamento", type="primary", use_container_width=True):
            # Resolve AI clients based on selected provider
            anthropic_client = None
            openai_client = None
            if use_ai:
                if ai_provider == "claude":
                    anthropic_client = get_anthropic_client()
                    if anthropic_client is None:
                        use_ai = False
                else:
                    openai_client = get_lmstudio_client(lmstudio_url)
                    if openai_client is None:
                        st.error(
                            f"Não foi possível conectar ao LM Studio em `{lmstudio_url}`. "
                            "Verifique se o servidor está rodando.",
                            icon="🔴",
                        )
                        use_ai = False

            progress = st.progress(0, text="Iniciando...")
            status = st.empty()

            # Step 1 — Preprocess
            status.write("**Etapa 1/4** — Limpeza estrutural do PDF...")
            progress.progress(10, text="Limpando estrutura...")
            cleaned = preprocess(
                st.session_state["page_data"],
                remove_headers_footers=opt_headers,
                remove_irrelevant=opt_irrelevant,
                clean_whitespace=opt_whitespace,
            )
            st.session_state["cleaned_pages"] = cleaned
            st.session_state["preproc_stats"] = get_stats(
                st.session_state["page_data"], cleaned
            )

            # Step 2 — Chunk
            status.write("**Etapa 2/4** — Dividindo em chunks...")
            progress.progress(30, text="Criando chunks...")
            chunks = build_chunks(
                cleaned,
                chunk_size_tokens=chunk_size,
                overlap_sentences=overlap,
                respect_headings=respect_headings,
            )
            st.session_state["chunks"] = chunks

            # Step 3 — AI compression (optional)
            provider_label = "Claude" if ai_provider == "claude" else "LM Studio"
            active_client = anthropic_client if ai_provider == "claude" else None

            if use_ai and chunks:
                status.write(
                    f"**Etapa 3/4** — Comprimindo {len(chunks)} chunks com {provider_label}..."
                )
                chunk_progress = st.progress(0, text="Comprimindo chunk 0...")

                def _update_chunk_progress(current: int, total: int) -> None:
                    pct = int(current / total * 40) + 30  # 30→70
                    chunk_progress.progress(pct, text=f"Comprimindo chunk {current}/{total}...")
                    progress.progress(pct, text=f"Comprimindo chunk {current}/{total}...")

                optimized = optimize_all(
                    active_client,
                    chunks,
                    compression_model,
                    _update_chunk_progress,
                    provider=ai_provider,
                    openai_client=openai_client,
                )
                chunk_progress.empty()
            else:
                status.write("**Etapa 3/4** — Empacotando chunks (sem compressão AI)...")
                progress.progress(70, text="Empacotando chunks...")
                optimized = wrap_without_ai(chunks)

            st.session_state["optimized_chunks"] = optimized
            st.session_state["ai_stats"] = get_optimization_stats(optimized)

            # Step 4 — Token counting
            status.write("**Etapa 4/4** — Contando tokens...")
            progress.progress(85, text="Contando tokens...")

            original_text = "\n\n".join(
                p.raw_text for p in st.session_state["page_data"] if p.raw_text.strip()
            )
            optimized_text = "\n\n".join(c.final_text for c in optimized)

            client_for_count = get_anthropic_client()
            reports = build_reports(
                original_text,
                optimized_text,
                openai_target,
                claude_target,
                client_for_count,
            )
            st.session_state["token_reports"] = reports
            st.session_state["processing_done"] = True

            progress.progress(100, text="Concluído!")
            status.success("Processamento concluído!", icon="✅")

        # ── Results ────────────────────────────────────────────────────────
        if st.session_state["processing_done"]:
            st.divider()

            # Summary metrics
            reports: list[TokenReport] = st.session_state["token_reports"]
            if reports:
                cols = st.columns(len(reports) * 2)
                for i, r in enumerate(reports):
                    with cols[i * 2]:
                        st.metric(
                            f"Tokens originais ({r.model_name})",
                            format_number(r.original_tokens),
                        )
                    with cols[i * 2 + 1]:
                        delta = -(r.original_tokens - r.optimized_tokens)
                        st.metric(
                            f"Tokens otimizados ({r.model_name})",
                            format_number(r.optimized_tokens),
                            delta=format_number(delta),
                            delta_color="inverse",
                        )

            # Before / After preview
            st.subheader("Comparação: Original vs. Otimizado")
            optimized_chunks = st.session_state["optimized_chunks"]
            if optimized_chunks:
                sample = optimized_chunks[0]
                col_orig, col_opt = st.columns(2)
                with col_orig:
                    st.caption("Texto original (chunk 1)")
                    st.text_area(
                        "original",
                        value=truncate_text(sample.original.text, 800),
                        height=200,
                        disabled=True,
                        label_visibility="collapsed",
                    )
                with col_opt:
                    st.caption("Texto otimizado (chunk 1)")
                    st.text_area(
                        "otimizado",
                        value=truncate_text(sample.final_text, 800),
                        height=200,
                        disabled=True,
                        label_visibility="collapsed",
                    )

            # Chunk table
            with st.expander("Ver todos os chunks"):
                rows = []
                for c in optimized_chunks:
                    rows.append(
                        {
                            "Chunk": c.original.index + 1,
                            "Páginas": str(c.original.page_refs),
                            "Tokens originais (~)": c.original.token_estimate,
                            "Tokens otimizados (~)": len(c.final_text) // 4,
                            "Comprimido": "✅" if c.compressed_text else "—",
                        }
                    )
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

            if not use_ai:
                st.info(
                    "Apenas limpeza estrutural aplicada. Ative **Compressão AI** "
                    "na barra lateral para redução adicional de 40-60%.",
                    icon="💡",
                )

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Export & Stats
# ════════════════════════════════════════════════════════════════════════════

with tab_export:
    if not st.session_state["processing_done"]:
        st.info("Execute o processamento na aba anterior para habilitar a exportação.")
    else:
        optimized_chunks = st.session_state["optimized_chunks"]
        reports: list[TokenReport] = st.session_state["token_reports"]
        filename = st.session_state["filename"]
        preproc_stats: dict = st.session_state["preproc_stats"]
        ai_stats: dict = st.session_state["ai_stats"]

        # ── Token comparison chart ─────────────────────────────────────────
        st.subheader("Comparação de Tokens por Modelo")
        if reports:
            chart_data = pd.DataFrame(
                {
                    "Modelo": [r.model_name for r in reports] * 2,
                    "Tipo": ["Original"] * len(reports) + ["Otimizado"] * len(reports),
                    "Tokens": [r.original_tokens for r in reports]
                    + [r.optimized_tokens for r in reports],
                }
            )
            pivot = chart_data.pivot(index="Modelo", columns="Tipo", values="Tokens")
            st.bar_chart(pivot)

        # ── Cost table ─────────────────────────────────────────────────────
        if reports:
            st.subheader("Estimativa de Custo (USD)")
            cost_rows = [
                {
                    "Modelo": r.model_name,
                    "Tokens originais": format_number(r.original_tokens),
                    "Tokens otimizados": format_number(r.optimized_tokens),
                    "Redução": f"{r.reduction_pct}%",
                    "Custo original (USD)": f"${r.cost_original:.4f}",
                    "Custo otimizado (USD)": f"${r.cost_optimized:.4f}",
                    "Economia (USD)": f"${r.cost_original - r.cost_optimized:.4f}",
                }
                for r in reports
            ]
            st.dataframe(pd.DataFrame(cost_rows), use_container_width=True)
            st.caption("Preços aproximados baseados em tarifa de entrada (input). Consulte a documentação oficial de cada provedor.")

        # ── Processing summary ─────────────────────────────────────────────
        st.subheader("Resumo do Processamento")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Páginas totais", preproc_stats["total_pages"])
        c2.metric("Páginas removidas", preproc_stats["removed_pages"])
        c3.metric("Tabelas encontradas", preproc_stats["tables_found"])
        c4.metric("Chunks processados", ai_stats["total_chunks"])

        if use_ai:
            c5, c6 = st.columns(2)
            c5.metric("Chunks comprimidos", ai_stats["compressed_chunks"])
            c6.metric("Redução de chars (AI)", f"{ai_stats['char_reduction_pct']}%")

        # ── Downloads ──────────────────────────────────────────────────────
        st.subheader("Exportar")
        base_name = filename.rsplit(".", 1)[0] if "." in filename else filename

        col_md, col_txt, col_json = st.columns(3)

        with col_md:
            md_content = to_markdown(optimized_chunks, filename, reports)
            st.download_button(
                "⬇️ Markdown (.md)",
                data=md_content.encode("utf-8"),
                file_name=f"{base_name}_otimizado.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with col_txt:
            txt_content = to_plain_text(optimized_chunks, filename, reports)
            st.download_button(
                "⬇️ Texto plano (.txt)",
                data=txt_content.encode("utf-8"),
                file_name=f"{base_name}_otimizado.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with col_json:
            json_content = to_json(optimized_chunks, filename, reports)
            st.download_button(
                "⬇️ JSON estruturado (.json)",
                data=json_content.encode("utf-8"),
                file_name=f"{base_name}_otimizado.json",
                mime="application/json",
                use_container_width=True,
            )
