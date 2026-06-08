from __future__ import annotations

import io
import os
import zipfile

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.ai_optimizer import get_optimization_stats, optimize_all, wrap_without_ai
from src.chunker import build_chunks
from src.excel_parser import is_excel_file, parse_excel
from src.exporter import to_json, to_markdown, to_plain_text
from src.pdf_parser import is_scanned_pdf, parse_pdf
from src.preprocessor import get_stats, preprocess
from src.token_counter import (
    CLAUDE_MODELS,
    OPENAI_MODELS,
    TokenReport,
    build_reports,
)
from src.word_parser import is_word_file, parse_word
from utils.helpers import (
    format_number,
    get_anthropic_client,
    get_lmstudio_client,
    list_lmstudio_models,
    truncate_text,
)

load_dotenv()

# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Otimização de arquivos para redução de Tokens LLM",
    page_icon="📄",
    layout="wide",
)

# ─── Session state ────────────────────────────────────────────────────────────

_STATE_DEFAULTS: dict = {
    "uploaded_files": [],   # list[{"filename": str, "page_data": list[PageData]}]
    "batch_results": [],    # list[{filename, optimized_chunks, token_reports, preproc_stats, ai_stats}]
    "processing_done": False,
    "lmstudio_models": [],
    "upload_key": 0,        # incrementado para forçar reset do file_uploader
}

for _k, _v in _STATE_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ─── Helpers ─────────────────────────────────────────────────────────────────

_FILE_TYPE_LABELS = {
    "pdf": "PDF",
    "xlsx": "Excel",
    "xls": "Excel",
    "csv": "CSV",
    "docx": "Word",
}


def _file_type_label(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return _FILE_TYPE_LABELS.get(ext, ext.upper())


def _parse_file(file_bytes: bytes, filename: str):
    if is_excel_file(filename):
        return parse_excel(file_bytes, filename)
    if is_word_file(filename):
        return parse_word(file_bytes)
    return parse_pdf(file_bytes)


def _build_zip(batch_results: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for res in batch_results:
            base = res["filename"].rsplit(".", 1)[0] if "." in res["filename"] else res["filename"]
            md = to_markdown(res["optimized_chunks"], res["filename"], res["token_reports"])
            zf.writestr(f"{base}_otimizado.md", md.encode("utf-8"))
    buf.seek(0)
    return buf.getvalue()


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
                help="Haiku é mais rápido e barato; Sonnet produz melhor qualidade.",
            )
            if get_anthropic_client() is None:
                st.warning(
                    "Variável `ANTHROPIC_API_KEY` não configurada. "
                    "A compressão será desativada.",
                    icon="⚠️",
                )
                use_ai = False
        else:
            lmstudio_url = st.text_input(
                "URL do servidor LM Studio",
                value="http://localhost:1234/v1",
                help="Padrão do LM Studio: http://localhost:1234/v1",
            )
            col_btn, col_status = st.columns([1, 2])
            with col_btn:
                if st.button("🔄 Carregar modelos", use_container_width=True):
                    with st.spinner("Conectando..."):
                        found = list_lmstudio_models(lmstudio_url)
                        st.session_state["lmstudio_models"] = found
                    with col_status:
                        if found:
                            st.success(f"{len(found)} modelo(s)", icon="✅")
                        else:
                            st.error("Servidor inacessível", icon="🔴")

            available_models = st.session_state["lmstudio_models"]
            if available_models:
                compression_model = st.selectbox("Modelo local", options=available_models)
            else:
                compression_model = st.text_input(
                    "Modelo local (nome manual)",
                    value="",
                    placeholder="ex: Meta-Llama-3-8B-Instruct",
                )
                if not compression_model.strip():
                    st.info("Carregue os modelos ou insira o nome.", icon="ℹ️")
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

st.title("📄 Conversor de Arquivos → Otimizador de Tokens para LLMs")
st.caption(
    "Reduza o custo de tokens: remove ruído estrutural e comprime semanticamente o conteúdo. "
    "Suporta PDF, Excel (.xlsx/.xls), CSV e Word (.docx) — até 20 arquivos por vez."
)

tab_upload, tab_process, tab_export = st.tabs(
    ["1️⃣ Upload & Configurar", "2️⃣ Processar & Otimizar", "3️⃣ Exportar & Estatísticas"]
)

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload & Configure
# ════════════════════════════════════════════════════════════════════════════

def _reset_session() -> None:
    st.session_state["uploaded_files"] = []
    st.session_state["batch_results"] = []
    st.session_state["processing_done"] = False
    st.session_state["upload_key"] += 1


with tab_upload:
    col_title, col_clear = st.columns([5, 1])
    col_title.subheader("Arquivos")
    if st.session_state["uploaded_files"]:
        if col_clear.button("🗑️ Limpar", use_container_width=True, help="Limpar seleção de arquivos"):
            _reset_session()
            st.rerun()

    uploaded = st.file_uploader(
        "Selecione até 20 arquivos",
        type=["pdf", "xlsx", "xls", "csv", "docx"],
        accept_multiple_files=True,
        help="PDF, Excel (.xlsx/.xls), CSV ou Word (.docx).",
        key=f"uploader_{st.session_state['upload_key']}",
    )

    if uploaded:
        if len(uploaded) > 20:
            st.error("Máximo de 20 arquivos por vez. Remova alguns e tente novamente.", icon="🚫")
            st.session_state["uploaded_files"] = []
        else:
            parsed_files = []
            errors = []
            progress_bar = st.progress(0, text="Carregando arquivos...")

            for i, f in enumerate(uploaded):
                progress_bar.progress((i + 1) / len(uploaded), text=f"Lendo {f.name}...")
                try:
                    file_bytes = f.read()
                    page_data = _parse_file(file_bytes, f.name)
                    parsed_files.append({"filename": f.name, "page_data": page_data})
                except Exception as exc:
                    errors.append(f"{f.name}: {exc}")

            progress_bar.empty()
            st.session_state["uploaded_files"] = parsed_files
            # Reset previous results when new files are uploaded
            st.session_state["batch_results"] = []
            st.session_state["processing_done"] = False

            if errors:
                for err in errors:
                    st.error(err, icon="🚫")

            # Summary table
            if parsed_files:
                rows = []
                for entry in parsed_files:
                    pd_list = entry["page_data"]
                    valid = [p for p in pd_list if not p.is_irrelevant]
                    rows.append({
                        "Arquivo": entry["filename"],
                        "Tipo": _file_type_label(entry["filename"]),
                        "Páginas / Abas": len(valid),
                        "Status": "⚠️ Escaneado" if (
                            not is_excel_file(entry["filename"])
                            and not is_word_file(entry["filename"])
                            and is_scanned_pdf(pd_list)
                        ) else "✅ OK",
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                st.success(f"**{len(parsed_files)} arquivo(s)** carregado(s) com sucesso.", icon="✅")

                # Preview of first file
                first = parsed_files[0]
                first_page = next((p for p in first["page_data"] if not p.is_irrelevant), None)
                if first_page:
                    with st.expander(f"Prévia: {first['filename']}", expanded=True):
                        preview = (
                            first_page.tables_md[0]
                            if first_page.tables_md and not first_page.raw_text.strip()
                            else first_page.raw_text
                        )
                        st.text_area(
                            "Conteúdo extraído (primeiros 800 chars)",
                            value=truncate_text(preview, 800),
                            height=200,
                            disabled=True,
                        )

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Process & Optimize
# ════════════════════════════════════════════════════════════════════════════

with tab_process:
    uploaded_files: list[dict] = st.session_state["uploaded_files"]

    if not uploaded_files:
        st.info("Faça o upload de arquivos na aba anterior para começar.")
    else:
        n_files = len(uploaded_files)
        btn_label = f"🚀 Processar {n_files} arquivo(s)"
        if st.button(btn_label, type="primary", use_container_width=True):

            # Resolve AI clients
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
                            f"Não foi possível conectar ao LM Studio em `{lmstudio_url}`.",
                            icon="🔴",
                        )
                        use_ai = False

            client_for_count = get_anthropic_client()
            provider_label = "Claude" if ai_provider == "claude" else "LM Studio"
            active_client = anthropic_client if ai_provider == "claude" else None

            file_progress = st.progress(0, text="Iniciando...")
            step_status = st.empty()
            chunk_bar = st.empty()

            batch_results: list[dict] = []

            for file_idx, entry in enumerate(uploaded_files):
                fname = entry["filename"]
                page_data = entry["page_data"]
                file_progress.progress(
                    file_idx / n_files,
                    text=f"Arquivo {file_idx + 1}/{n_files}: {fname}",
                )

                # Step 1 — Preprocess
                step_status.write(f"**{fname}** — Etapa 1/4: Limpeza estrutural...")
                cleaned = preprocess(
                    page_data,
                    remove_headers_footers=opt_headers,
                    remove_irrelevant=opt_irrelevant,
                    clean_whitespace=opt_whitespace,
                )
                preproc_stats = get_stats(page_data, cleaned)

                # Step 2 — Chunk
                step_status.write(f"**{fname}** — Etapa 2/4: Dividindo em chunks...")
                chunks = build_chunks(
                    cleaned,
                    chunk_size_tokens=chunk_size,
                    overlap_sentences=overlap,
                    respect_headings=respect_headings,
                )

                # Step 3 — AI compression
                if use_ai and chunks:
                    step_status.write(
                        f"**{fname}** — Etapa 3/4: Comprimindo {len(chunks)} chunks com {provider_label}..."
                    )
                    _cb_bar = chunk_bar.progress(0, text="")

                    def _cb(current: int, total: int, _bar=_cb_bar, _fi=file_idx) -> None:
                        inner = current / total
                        _bar.progress(inner, text=f"Chunk {current}/{total}")

                    optimized = optimize_all(
                        active_client,
                        chunks,
                        compression_model,
                        _cb,
                        provider=ai_provider,
                        openai_client=openai_client,
                    )
                    chunk_bar.empty()
                else:
                    step_status.write(f"**{fname}** — Etapa 3/4: Empacotando chunks...")
                    optimized = wrap_without_ai(chunks)

                ai_stats = get_optimization_stats(optimized)

                # Step 4 — Token counting
                step_status.write(f"**{fname}** — Etapa 4/4: Contando tokens...")
                original_text = "\n\n".join(p.raw_text for p in page_data if p.raw_text.strip())
                # Also include table content for token counting
                for p in page_data:
                    for tmd in p.tables_md:
                        original_text += "\n\n" + tmd
                optimized_text = "\n\n".join(c.final_text for c in optimized)

                reports = build_reports(
                    original_text,
                    optimized_text,
                    openai_target,
                    claude_target,
                    client_for_count,
                )

                batch_results.append({
                    "filename": fname,
                    "page_data": page_data,
                    "optimized_chunks": optimized,
                    "token_reports": reports,
                    "preproc_stats": preproc_stats,
                    "ai_stats": ai_stats,
                })

            file_progress.progress(1.0, text="Concluído!")
            step_status.success(
                f"✅ {n_files} arquivo(s) processado(s) com sucesso!", icon="✅"
            )

            st.session_state["batch_results"] = batch_results
            st.session_state["processing_done"] = True

        # ── Results ──────────────────────────────────────────────────────────
        if st.session_state["processing_done"] and st.session_state["batch_results"]:
            batch_results: list[dict] = st.session_state["batch_results"]
            st.divider()

            # Aggregate token metrics (using first report model of each result)
            all_reports: list[TokenReport] = [
                r for res in batch_results for r in res["token_reports"]
            ]
            models_seen: list[str] = []
            for r in all_reports:
                if r.model_name not in models_seen:
                    models_seen.append(r.model_name)

            agg_cols = st.columns(len(models_seen) * 2)
            for i, model in enumerate(models_seen):
                model_reports = [r for r in all_reports if r.model_name == model]
                orig = sum(r.original_tokens for r in model_reports)
                opt = sum(r.optimized_tokens for r in model_reports)
                pct = round((1 - opt / max(1, orig)) * 100, 1)
                with agg_cols[i * 2]:
                    st.metric(f"Original ({model})", format_number(orig))
                with agg_cols[i * 2 + 1]:
                    st.metric(
                        f"Otimizado ({model})",
                        format_number(opt),
                        delta=f"-{pct}%",
                        delta_color="inverse",
                    )

            # Sample before/after from first file
            first_res = batch_results[0]
            if first_res["optimized_chunks"]:
                st.subheader(f"Comparação: {first_res['filename']}")
                sample = first_res["optimized_chunks"][0]
                col_orig, col_opt = st.columns(2)
                with col_orig:
                    st.caption("Original (chunk 1)")
                    st.text_area("orig", value=truncate_text(sample.original.text, 600),
                                 height=180, disabled=True, label_visibility="collapsed")
                with col_opt:
                    st.caption("Otimizado (chunk 1)")
                    st.text_area("opt", value=truncate_text(sample.final_text, 600),
                                 height=180, disabled=True, label_visibility="collapsed")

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
    if not st.session_state["processing_done"] or not st.session_state["batch_results"]:
        st.info("Execute o processamento na aba anterior para habilitar a exportação.")
    else:
        batch_results: list[dict] = st.session_state["batch_results"]

        if st.button("🔄 Novo lote de arquivos", use_container_width=True,
                     help="Limpa os resultados e volta para a seleção de arquivos"):
            _reset_session()
            st.rerun()

        st.divider()

        # ── Per-file stats table ───────────────────────────────────────────
        st.subheader("Resumo por Arquivo")
        stat_rows = []
        for res in batch_results:
            ps = res["preproc_stats"]
            ai = res["ai_stats"]
            first_report = res["token_reports"][0] if res["token_reports"] else None
            stat_rows.append({
                "Arquivo": res["filename"],
                "Tipo": _file_type_label(res["filename"]),
                "Páginas/Abas": ps["total_pages"],
                "Removidas": ps["removed_pages"],
                "Tabelas": ps["tables_found"],
                "Chunks": ai["total_chunks"],
                "Tokens orig.": format_number(first_report.original_tokens) if first_report else "—",
                "Tokens otim.": format_number(first_report.optimized_tokens) if first_report else "—",
                "Redução": f"{first_report.reduction_pct}%" if first_report else "—",
            })
        st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)

        # ── Aggregate token chart ──────────────────────────────────────────
        all_reports = [r for res in batch_results for r in res["token_reports"]]
        if all_reports:
            st.subheader("Comparação de Tokens (agregado)")
            models_seen: list[str] = []
            for r in all_reports:
                if r.model_name not in models_seen:
                    models_seen.append(r.model_name)

            chart_data = pd.DataFrame({
                "Modelo": models_seen * 2,
                "Tipo": ["Original"] * len(models_seen) + ["Otimizado"] * len(models_seen),
                "Tokens": [
                    sum(r.original_tokens for r in all_reports if r.model_name == m)
                    for m in models_seen
                ] + [
                    sum(r.optimized_tokens for r in all_reports if r.model_name == m)
                    for m in models_seen
                ],
            })
            pivot = chart_data.pivot(index="Modelo", columns="Tipo", values="Tokens")
            st.bar_chart(pivot)

            # Cost table
            st.subheader("Estimativa de Custo Agregada (USD)")
            cost_rows = []
            for model in models_seen:
                model_reports = [r for r in all_reports if r.model_name == model]
                cost_rows.append({
                    "Modelo": model,
                    "Tokens originais": format_number(sum(r.original_tokens for r in model_reports)),
                    "Tokens otimizados": format_number(sum(r.optimized_tokens for r in model_reports)),
                    "Custo original (USD)": f"${sum(r.cost_original for r in model_reports):.4f}",
                    "Custo otimizado (USD)": f"${sum(r.cost_optimized for r in model_reports):.4f}",
                    "Economia (USD)": f"${sum(r.cost_original - r.cost_optimized for r in model_reports):.4f}",
                })
            st.dataframe(pd.DataFrame(cost_rows), use_container_width=True, hide_index=True)
            st.caption("Preços aproximados (input). Consulte a documentação oficial de cada provedor.")

        # ── Downloads ─────────────────────────────────────────────────────
        st.subheader("Exportar")

        # ZIP download (all files at once)
        zip_bytes = _build_zip(batch_results)
        st.download_button(
            f"⬇️ Baixar tudo como ZIP ({len(batch_results)} arquivo(s))",
            data=zip_bytes,
            file_name="otimizados.zip",
            mime="application/zip",
            use_container_width=True,
            type="primary",
        )

        st.divider()
        st.write("**Downloads individuais:**")

        # Individual file downloads in a grid
        cols_per_row = 3
        for row_start in range(0, len(batch_results), cols_per_row):
            row_items = batch_results[row_start: row_start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, res in zip(cols, row_items):
                base = res["filename"].rsplit(".", 1)[0] if "." in res["filename"] else res["filename"]
                md = to_markdown(res["optimized_chunks"], res["filename"], res["token_reports"])
                with col:
                    st.download_button(
                        f"⬇️ {res['filename']}",
                        data=md.encode("utf-8"),
                        file_name=f"{base}_otimizado.md",
                        mime="text/markdown",
                        use_container_width=True,
                        key=f"dl_{res['filename']}",
                    )
