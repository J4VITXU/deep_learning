"""

gui/app.py

==========

Interfaz gráfica (Streamlit) del proyecto Futsal AI.

 

Permite al usuario:

1. Subir un vídeo (.mp4 / .avi / .mov).

2. Elegir qué modelo(s) ejecutar:

     - Detector  (YOLO)

     - Classifier (equipos)

     - LSTM      (trayectorias)

     - VLM       (descripción en texto)

   Se pueden marcar varios; se ejecutan en orden, uno tras otro.

3. Ver el progreso en vivo de cada modelo.

4. Reproducir cada vídeo resultante en la propia página.

5. Descargar cada resultado (vídeos .mp4 y el .txt del VLM).

 

Ejecutar desde la raíz del proyecto:

    streamlit run gui/app.py

"""

 

from __future__ import annotations

 

import time

from pathlib import Path

 

import streamlit as st

 

from pipeline import (

    GUI_OUTPUTS_DIR,

    run_classifier,

    run_detector,

    run_lstm,

    run_vlm,

)

 

 

# ============================================================================

# Configuración de la página

# ============================================================================

st.set_page_config(

    page_title="Futsal AI — Análisis de vídeo",

    page_icon="⚽",

    layout="wide",

    initial_sidebar_state="collapsed",

)

 

# Un pequeño toque de estilo, sin pasarse

st.markdown(

    """

    <style>

        .main > div { padding-top: 1.5rem; }

        .stButton > button {

            width: 100%;

            padding: 0.6rem 1rem;

            font-weight: 600;

            border-radius: 10px;

        }

        .model-card {

            background: #f7f7f9;

            border: 1px solid #e3e3e8;

            border-radius: 12px;

            padding: 1rem 1.2rem;

            margin-bottom: 0.6rem;

        }

        .stat-pill {

            display: inline-block;

            background: #eef2ff;

            color: #3730a3;

            padding: 0.2rem 0.6rem;

            border-radius: 999px;

            font-size: 0.85rem;

            margin-right: 0.4rem;

        }

        h1, h2, h3 { letter-spacing: -0.01em; }

    </style>

    """,

    unsafe_allow_html=True,

)

 

 

# ============================================================================

# Carpeta donde se guardan los vídeos subidos por el usuario

# ============================================================================

UPLOAD_DIR = GUI_OUTPUTS_DIR / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

 

 

# ============================================================================

# Catálogo de modelos disponibles

# ============================================================================

# Modelos que se pueden encadenar en el vídeo combinado (los que producen .mp4).

# El VLM queda fuera porque su salida es texto.

CHAINABLE = ["detector", "classifier", "lstm"]

 

MODELS = {

    "detector": {

        "label": "🎯  Detector",

        "desc": "Detecta jugadores, portero, árbitro y balón con YOLO.",

        "fn": run_detector,

        "out_ext": ".mp4",

        "kind": "video",

    },

    "classifier": {

        "label": "👕  Clasificador de equipos",

        "desc": "Asigna cada jugador a su equipo según el color de la camiseta.",

        "fn": run_classifier,

        "out_ext": ".mp4",

        "kind": "video",

    },

    "lstm": {

        "label": "🧭  Predicción de trayectorias (LSTM)",

        "desc": "Sigue a cada jugador y predice hacia dónde se moverá.",

        "fn": run_lstm,

        "out_ext": ".mp4",

        "kind": "video",

    },

    "vlm": {

        "label": "📝  Descripción de la jugada (VLM)",

        "desc": "Genera una descripción textual con BLIP-2 en 3 instantes del vídeo.",

        "fn": run_vlm,

        "out_ext": ".txt",

        "kind": "text",

    },

}

 

 

# ============================================================================

# Estado de sesión — guardamos resultados entre reruns de Streamlit

# ============================================================================

if "results" not in st.session_state:

    st.session_state.results = {}   # {model_key: {"path": Path, "stats": dict}}

if "last_input" not in st.session_state:

    st.session_state.last_input = None

 

 

# ============================================================================

# Cabecera

# ============================================================================

st.title("⚽ Futsal AI")

st.caption(

    "Sube un vídeo de un partido y elige qué análisis quieres ejecutar. "

    "Puedes pedir uno solo, varios o los cuatro a la vez."

)

st.divider()

 

 

# ============================================================================

# 1. Subida de vídeo

# ============================================================================

st.subheader("1. Sube tu vídeo")

uploaded = st.file_uploader(

    "Formatos admitidos: MP4, AVI, MOV",

    type=["mp4", "avi", "mov", "mkv"],

    accept_multiple_files=False,

)

 

video_path: Path | None = None

if uploaded is not None:

    # Si el usuario sube un vídeo distinto al anterior, limpiamos resultados viejos

    if st.session_state.last_input != uploaded.name:

        st.session_state.results = {}

        st.session_state.last_input = uploaded.name

 

    video_path = UPLOAD_DIR / uploaded.name

    if not video_path.exists() or video_path.stat().st_size != len(uploaded.getbuffer()):

        with open(video_path, "wb") as f:

            f.write(uploaded.getbuffer())

 

    col_a, col_b = st.columns([2, 1])

    with col_a:

        st.video(str(video_path))

    with col_b:

        st.markdown("**Archivo cargado**")

        st.code(uploaded.name, language=None)

        st.markdown(

            f"<span class='stat-pill'>{len(uploaded.getbuffer()) / 1e6:.1f} MB</span>",

            unsafe_allow_html=True,

        )

 

 

# ============================================================================

# 2. Selección de modelos

# ============================================================================

st.divider()

st.subheader("2. Elige qué modelo(s) quieres ejecutar")

 

cols = st.columns(4)

selected: list[str] = []

for col, (key, meta) in zip(cols, MODELS.items()):

    with col:

        st.markdown(

            f"<div class='model-card'><strong>{meta['label']}</strong><br>"

            f"<span style='color:#555;font-size:0.9rem'>{meta['desc']}</span></div>",

            unsafe_allow_html=True,

        )

        if st.checkbox("Incluir", key=f"chk_{key}"):

            selected.append(key)

 

st.markdown("")

c1, c2, c3 = st.columns([1, 1, 2])

# with c1:

#     select_all = st.button("✅  Seleccionar los 4")

# with c2:

#     clear_all = st.button("🧹  Limpiar selección")

 

# if select_all:

#     for key in MODELS:

#         st.session_state[f"chk_{key}"] = True

#     st.rerun()

 

# if clear_all:

#     for key in MODELS:

#         st.session_state[f"chk_{key}"] = False

#     st.rerun()

 

 

# ============================================================================

# 3. Ejecución

# ============================================================================

st.divider()

st.subheader("3. Ejecutar análisis")

 

ready = (video_path is not None) and (len(selected) > 0)

run_btn = st.button(

    f"▶  Ejecutar ({len(selected)} modelo{'s' if len(selected) != 1 else ''})"

    if ready else "▶  Ejecutar",

    disabled=not ready,

    type="primary",

)

 

if not ready:

    if video_path is None:

        st.info("Sube primero un vídeo.")

    elif len(selected) == 0:

        st.info("Marca al menos un modelo.")

 

 

# ----------------------------------------------------------------------------

# Disparar el procesamiento

# ----------------------------------------------------------------------------

if run_btn and ready:

    # Limpiamos resultados previos para este input

    st.session_state.results = {}

 

    # Un placeholder global que actualizamos por modelo

    global_status = st.empty()

    overall_bar = st.progress(0.0)

 

    total_models = len(selected)

    base_name = Path(video_path.name).stem

 

    for idx, model_key in enumerate(selected):

        meta = MODELS[model_key]

        out_path = GUI_OUTPUTS_DIR / f"{base_name}__{model_key}{meta['out_ext']}"

 

        global_status.markdown(

            f"### Ejecutando **{meta['label']}**  ·  {idx + 1} / {total_models}"

        )

        model_bar = st.progress(0.0)

        model_msg = st.empty()

 

        def _progress_cb(fraction: float, message: str,

                         _bar=model_bar, _msg=model_msg,

                         _idx=idx, _total=total_models):

            _bar.progress(min(max(fraction, 0.0), 1.0))

            _msg.caption(message)

            overall_bar.progress((_idx + fraction) / _total)

 

        t0 = time.time()

        try:

            stats = meta["fn"](video_path, out_path, _progress_cb)

        except Exception as e:

            model_msg.error(f"❌ Error en {meta['label']}: {e}")

            st.exception(e)

            continue

        elapsed = time.time() - t0

 

        st.session_state.results[model_key] = {

            "path": out_path,

            "stats": stats,

            "elapsed": elapsed,

        }

        model_bar.progress(1.0)

        model_msg.success(f"✔ Completado en {elapsed:.1f} s")

 

    # ------------------------------------------------------------------

    # Vídeo combinado: encadena los modelos visuales seleccionados

    # ------------------------------------------------------------------

    chain = [k for k in selected if k in CHAINABLE]

    if len(chain) >= 2:

        global_status.markdown(

            f"### Generando vídeo **combinado** ({' → '.join(MODELS[k]['label'].split('  ')[-1] for k in chain)})"

        )

        combo_bar = st.progress(0.0)

        combo_msg = st.empty()

 

        combo_out = GUI_OUTPUTS_DIR / f"{base_name}__combinado.mp4"

        combo_stats: dict = {"chain": chain, "stages": {}}

 

        # Vamos encadenando: la salida de un modelo es la entrada del siguiente.

        # Para los intermedios usamos archivos temporales para no pisar los individuales.

        current_input = video_path

        intermediates: list[Path] = []

        combo_t0 = time.time()

        combo_failed = False

 

        for stage_idx, model_key in enumerate(chain):

            meta = MODELS[model_key]

            is_last = (stage_idx == len(chain) - 1)

            stage_out = combo_out if is_last else (

                GUI_OUTPUTS_DIR / f"{base_name}__combo_tmp_{stage_idx}_{model_key}.mp4"

            )

            if not is_last:

                intermediates.append(stage_out)

 

            def _combo_cb(fraction: float, message: str,

                          _idx=stage_idx, _total=len(chain),

                          _label=meta["label"]):

                stage_progress = (_idx + fraction) / _total

                combo_bar.progress(min(max(stage_progress, 0.0), 1.0))

                combo_msg.caption(f"{_label} · {message}")

 

            try:

                stage_stats = meta["fn"](current_input, stage_out, _combo_cb)

                combo_stats["stages"][model_key] = stage_stats

            except Exception as e:

                combo_msg.error(f"❌ Error encadenando {meta['label']}: {e}")

                st.exception(e)

                combo_failed = True

                break

 

            current_input = stage_out

 

        # Limpiamos intermedios (solo si todo fue bien)

        if not combo_failed:

            for p in intermediates:

                try:

                    p.unlink(missing_ok=True)

                except Exception:

                    pass

 

            combo_elapsed = time.time() - combo_t0

            st.session_state.results["__combo__"] = {

                "path": combo_out,

                "stats": combo_stats,

                "elapsed": combo_elapsed,

                "chain": chain,

            }

            combo_bar.progress(1.0)

            combo_msg.success(f"✔ Combinado generado en {combo_elapsed:.1f} s")

 

    overall_bar.progress(1.0)

    global_status.markdown("### ✅ Todos los modelos han terminado")

 

 

# ============================================================================

# 4. Resultados

# ============================================================================

if st.session_state.results:

    st.divider()

    st.subheader("4. Resultados")

 

    # Separamos el resultado combinado del resto: irá en su propia pestaña al final

    individual_keys = [k for k in st.session_state.results if k != "__combo__"]

    has_combo = "__combo__" in st.session_state.results

 

    tab_labels = [MODELS[k]["label"] for k in individual_keys]

    if has_combo:

        tab_labels.append("🎬  Vídeo combinado")

 

    tabs = st.tabs(tab_labels)

 

    # --- Pestañas individuales ---

    for tab, model_key in zip(tabs, individual_keys):

        with tab:

            info = st.session_state.results[model_key]

            meta = MODELS[model_key]

            out_path: Path = info["path"]

            stats: dict = info["stats"]

 

            if not out_path.exists():

                st.error(f"No se encontró el archivo de salida: {out_path}")

                continue

 

            # --- Vídeo o texto ---

            if meta["kind"] == "video":

                st.video(str(out_path))

            else:

                # VLM → mostrar texto en pantalla

                with st.expander("📄  Ver descripción generada", expanded=True):

                    st.text(out_path.read_text(encoding="utf-8"))

 

            # --- Stats ---

            cols_s = st.columns(4)

            cols_s[0].metric("Tiempo", f"{info['elapsed']:.1f} s")

            if "frames" in stats:

                cols_s[1].metric("Frames", stats["frames"])

            if "detections_by_class" in stats:

                total_det = sum(stats["detections_by_class"].values())

                cols_s[2].metric("Detecciones", total_det)

            if "tracked_ids" in stats:

                cols_s[2].metric("IDs seguidos", stats["tracked_ids"])

            if "predictions_made" in stats:

                cols_s[3].metric("Predicciones LSTM", stats["predictions_made"])

            if "n_frames_analyzed" in stats:

                cols_s[1].metric("Frames analizados", stats["n_frames_analyzed"])

 

            if "detections_by_class" in stats and stats["detections_by_class"]:

                st.markdown("**Detecciones por clase:**")

                pills = " ".join(

                    f"<span class='stat-pill'>{name}: {count}</span>"

                    for name, count in stats["detections_by_class"].items()

                )

                st.markdown(pills, unsafe_allow_html=True)

 

            # --- Botón de descarga ---

            with open(out_path, "rb") as f:

                st.download_button(

                    label=f"⬇  Descargar {out_path.name}",

                    data=f.read(),

                    file_name=out_path.name,

                    mime="video/mp4" if meta["kind"] == "video" else "text/plain",

                    key=f"dl_{model_key}",

                )

 

    # --- Pestaña del combinado ---

    if has_combo:

        with tabs[-1]:

            combo = st.session_state.results["__combo__"]

            combo_path: Path = combo["path"]

            chain = combo["chain"]

 

            chain_labels = [MODELS[k]["label"] for k in chain]

            st.markdown(

                "Este vídeo aplica los modelos seleccionados **en cadena**: "

                + " → ".join(f"**{lbl}**" for lbl in chain_labels)

            )

 

            if not combo_path.exists():

                st.error(f"No se encontró el archivo combinado: {combo_path}")

            else:

                st.video(str(combo_path))

 

                cols_s = st.columns(2)

                cols_s[0].metric("Tiempo total", f"{combo['elapsed']:.1f} s")

                cols_s[1].metric("Modelos encadenados", len(chain))

 

                with open(combo_path, "rb") as f:

                    st.download_button(

                        label=f"⬇  Descargar {combo_path.name}",

                        data=f.read(),

                        file_name=combo_path.name,

                        mime="video/mp4",

                        key="dl_combo",

                    )

 

 

# ============================================================================

# Footer

# ============================================================================

st.divider()

st.caption(

    "Futsal AI · Detector YOLO + Clasificador MLP + LSTM de trayectorias + VLM BLIP-2"

)