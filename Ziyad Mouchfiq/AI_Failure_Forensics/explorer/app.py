
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
from exports.exporter import (
    export_jsonl,
    export_csv,
    load_evaluation_dataset
)

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR))

from sdk.database import get_connection
from diagnosis.engine import diagnose_trace
from explorer.annotations import get_annotation, save_annotation


st.set_page_config(
    page_title="AI Failure Forensics",
    page_icon="🔍",
    layout="wide"
)


# ==========================================
# DATABASE FUNCTIONS
# ==========================================

def load_traces():

    conn = get_connection()

    try:

        return pd.read_sql_query(
            """
            SELECT *
            FROM traces
            ORDER BY start_time DESC
            """,
            conn
        )

    finally:
        conn.close()


def load_spans(trace_id):

    conn = get_connection()

    try:

        return pd.read_sql_query(
            """
            SELECT *
            FROM spans
            WHERE trace_id = ?
            ORDER BY step_order
            """,
            conn,
            params=(trace_id,)
        )

    finally:
        conn.close()


# ==========================================
# DASHBOARD
# ==========================================

st.title("🔍 AI Failure Forensics")

st.caption(
    "Outil d'Investigation et de Traçabilité "
    "des Défaillances pour Pipelines IA"
)

traces = load_traces()

total = len(traces)

success = len(
    traces[traces["status"] == "SUCCESS"]
)

failure = len(
    traces[traces["status"] == "FAILURE"]
)

anomalies = int(
    traces["root_cause"].notna().sum()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total des traces", total)
col2.metric("Exécutions réussies", success)
col3.metric("Exécutions échouées", failure)
col4.metric("Anomalies détectées", anomalies)

st.divider()


# ==========================================
# EXECUTION HISTORY
# ==========================================

st.subheader("Historique des exécutions")

st.dataframe(
    traces[
        [
            "trace_id",
            "input",
            "start_time",
            "status",
            "root_cause"
        ]
    ],
    width="stretch",
    hide_index=True
)

st.divider()


# ==========================================
# TRACE INVESTIGATION
# ==========================================

st.subheader("🔎 Investigation d'une trace")

if traces.empty:

    st.warning("Aucune trace disponible.")
    st.stop()


selected_trace_id = st.selectbox(
    "Sélectionner une trace",
    options=traces["trace_id"].tolist()
)

selected_trace = traces[
    traces["trace_id"] == selected_trace_id
].iloc[0]

spans = load_spans(selected_trace_id)

diagnosis = diagnose_trace(selected_trace_id)

root_cause = diagnosis["root_cause"]


# ==========================================
# TRACE INFORMATION
# ==========================================

st.markdown("### Informations générales")

info1, info2 = st.columns(2)

with info1:

    st.write("**Trace ID :**", selected_trace_id)

    st.write(
        "**Statut :**",
        selected_trace["status"]
    )

    st.write(
        "**Entrée initiale :**",
        selected_trace["input"]
    )

with info2:

    st.write(
        "**Début :**",
        selected_trace["start_time"]
    )

    st.write(
        "**Fin :**",
        selected_trace["end_time"]
    )

    st.write(
        "**Nombre d'étapes enregistrées :**",
        len(spans)
    )


# ==========================================
# DIAGNOSTIC RESULT
# ==========================================

st.markdown("### Résultat du diagnostic")

if diagnosis["status"] == "ANOMALY_DETECTED":

    st.error(
        f"Cause racine : {root_cause} | "
        f"Anomalie : {diagnosis['anomaly']}"
    )

elif diagnosis["status"] == "INCOMPLETE_TRACE":

    st.warning("Trace incomplète.")

else:

    st.success("Aucune anomalie détectée.")


# ==========================================
# PIPELINE TIMELINE
# ==========================================

st.markdown("### Chronologie du pipeline")

root_rows = spans[
    spans["step_name"] == root_cause
]

root_order = (
    int(root_rows.iloc[0]["step_order"])
    if not root_rows.empty
    else None
)

for _, span in spans.iterrows():

    step_name = span["step_name"]
    step_order = int(span["step_order"])
    status = span["status"]

    duration = (
        float(span["duration_ms"])
        if pd.notna(span["duration_ms"])
        else 0.0
    )

    title = (
        f"{step_order:02d} — "
        f"{step_name.replace('_', ' ').title()}"
        f" | {duration:.2f} ms"
    )

    if step_name == root_cause:

        st.error(
            f"🔴 {title} — Origine de la panne"
        )

    elif status == "SKIPPED":

        st.warning(
            f"⚪ {title} — Étape non exécutée"
        )

    elif root_order is not None and step_order > root_order:

        st.warning(
            f"🟠 {title} — Impact aval potentiel"
        )

    elif status == "FAILURE":

        st.error(
            f"🔴 {title} — Échec"
        )

    elif status == "SUCCESS":

        st.success(
            f"🟢 {title} — Succès"
        )

    else:

        st.info(
            f"{title} — {status}"
        )

    with st.expander(
        f"Détails : {step_name}"
    ):

        st.write("**Statut :**", status)

        st.write("**Début :**", span["start_time"])

        st.write("**Fin :**", span["end_time"])

        st.write(
            "**Durée :**",
            f"{duration:.2f} ms"
        )

        st.markdown("**Entrée**")

        st.code(
            str(span["input"])
            if pd.notna(span["input"])
            else "Non disponible",
            language="json"
        )

        st.markdown("**Sortie**")

        st.code(
            str(span["output"])
            if pd.notna(span["output"])
            else "Non disponible",
            language="json"
        )

        st.markdown("**Erreur**")

        if pd.notna(span["error"]):

            st.code(
                str(span["error"]),
                language="text"
            )

        else:

            st.write("Aucune erreur enregistrée.")
# ==========================================
# FAILURE STATISTICS
# ==========================================

st.divider()

st.subheader("📊 Statistiques des défaillances")

failure_counts = (
    traces["root_cause"]
    .value_counts()
    .reindex(
        ["extraction", "context_search", "generation"],
        fill_value=0
    )
)

statistics = pd.DataFrame({
    "Étape": [
        "Extraction",
        "Context Search",
        "Generation"
    ],
    "Nombre de pannes": failure_counts.values
})

total_anomalies = statistics["Nombre de pannes"].sum()

statistics["Pourcentage (%)"] = (
    statistics["Nombre de pannes"] / total_anomalies * 100
).round(2) if total_anomalies > 0 else 0.0

st.markdown("### Répartition des pannes par étape")

st.bar_chart(
    statistics,
    x="Étape",
    y="Nombre de pannes",
    color="#EF4444"
)

st.dataframe(
    statistics,
    hide_index=True,
    width="stretch"
)
# ==========================================
# HUMAN ANNOTATION
# ==========================================

st.divider()

st.subheader("📝 Annotation humaine")

if diagnosis["status"] != "ANOMALY_DETECTED":

    st.info(
        "Aucune anomalie détectée à annoter."
    )

else:

    existing = get_annotation(selected_trace_id)

    steps = [
        "extraction",
        "context_search",
        "generation"
    ]

    st.write(
        "**Diagnostic automatique :**",
        root_cause
    )

    default_root = (
        existing["corrected_root_cause"]
        if existing
        else root_cause
    )

    with st.form(
        key=f"annotation_{selected_trace_id}"
    ):

        validation = st.radio(
            "Validation du diagnostic",
            [
                "Diagnostic correct",
                "Diagnostic incorrect"
            ],
            index=(
                0 if not existing
                or existing["diagnosis_validated"]
                else 1
            )
        )

        corrected_root = st.selectbox(
            "Étape fautive validée",
            options=steps,
            index=steps.index(default_root)
        )

        comment = st.text_area(
            "Commentaire d'analyse",
            value=(
                existing["comment"] or ""
                if existing
                else ""
            ),
            height=100
        )

        expected_output = st.text_area(
            "Résultat attendu corrigé",
            value=(
                existing["expected_output"]
                if existing
                else ""
            ),
            height=150
        )

        submitted = st.form_submit_button(
            "Enregistrer l'annotation",
            type="primary"
        )

    if submitted:

        if not expected_output.strip():

            st.error(
                "Le résultat attendu est obligatoire."
            )

        elif (
            validation == "Diagnostic correct"
            and corrected_root != root_cause
        ):

            st.error(
                "L'étape validée doit correspondre "
                "au diagnostic automatique."
            )

        else:

            try:

                save_annotation(
                    trace_id=selected_trace_id,
                    diagnosis_validated=(
                        validation == "Diagnostic correct"
                    ),
                    corrected_root_cause=corrected_root,
                    comment=comment,
                    expected_output=expected_output
                )

                st.success(
                    "Annotation enregistrée avec succès."
                )

            except Exception as error:

                st.error(
                    f"Erreur d'enregistrement : {error}"
                )

    if existing:

        st.info(
            "Une annotation existe déjà pour cette trace. "
            "Vous pouvez la modifier."
        )
        # ==========================================
# DATASET EXPORT
# ==========================================

st.divider()

st.subheader("📥 Capitalisation dans le Dataset")

dataset = load_evaluation_dataset()

st.metric(
    "Nombre de cas annotés",
    len(dataset)
)

if not dataset:

    st.info(
        "Aucun cas annoté disponible pour l'export."
    )

else:

    st.dataframe(
        pd.DataFrame(dataset),
        hide_index=True,
        width="stretch"
    )

    if st.button(
        "Capitaliser dans le Dataset",
        type="primary"
    ):

        try:

            jsonl_path, jsonl_count = export_jsonl()

            csv_path, csv_count = export_csv()

            st.success(
                f"Export réussi : {jsonl_count} cas "
                "enregistrés aux formats JSONL et CSV."
            )

        except Exception as error:

            st.error(
                f"Erreur d'export : {error}"
            )