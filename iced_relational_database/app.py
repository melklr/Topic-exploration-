from __future__ import annotations

import sqlite3
import re
import json
from collections import Counter
from html import escape
from itertools import combinations
from math import cos, pi, sin
from pathlib import Path
from textwrap import shorten

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = ROOT / "iced_relational_database" / "iced_relational.sqlite"

st.set_page_config(
    page_title="ICED — Topic and maturity explorer",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_connection() -> sqlite3.Connection:
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DATABASE_PATH}")
    return sqlite3.connect(f"file:{DATABASE_PATH}?mode=ro", uri=True, check_same_thread=False)


@st.cache_data
def read_query(query: str, params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(query, get_connection(), params=params)


@st.cache_data
def load_topics() -> pd.DataFrame:
    result = read_query(
        "SELECT topic_id, topic_label FROM topics WHERE is_outlier = 0 ORDER BY topic_id"
    )
    result["topic_name"] = result.apply(
        lambda row: format_topic_name(row["topic_label"], row["topic_id"]),
        axis=1,
    )
    return result


def format_topic_name(value: object, topic_id: object = None) -> str:
    """Create a stable, traceable label from the representative topic terms."""
    raw = re.sub(r"^(?:Topic\s*)?T?\d+[_\s]*", "", str(value), flags=re.IGNORECASE)
    terms = [term.replace("-", " ").strip().lower() for term in re.split(r"[_\s]+", raw) if term.strip()]
    stopwords = {"topic", "none", "nan", "and", "the", "of", "for", "with"}
    terms = list(dict.fromkeys(term for term in terms if term not in stopwords))
    keywords = " · ".join(terms[:4]) if terms else "unlabelled"
    stable_id = f"T{int(topic_id) + 1:02d}" if pd.notna(topic_id) else "T?"
    return f"{stable_id} — {keywords}"


def choose_document_title(
    title_clean: object, metadata: object, fallback_title: object
) -> str:
    """Prefer a cleaned title, then metadata title fields, then the legacy title."""
    if isinstance(title_clean, str) and title_clean.strip():
        return title_clean.strip()
    if isinstance(metadata, str):
        try:
            metadata_value = json.loads(metadata)
        except json.JSONDecodeError:
            metadata_value = {}
        if isinstance(metadata_value, dict):
            for key in ("title_clean", "title", "document_title"):
                value = metadata_value.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return str(fallback_title or "Untitled document").strip()


@st.cache_data
def load_sources() -> list[str]:
    return read_query("SELECT source_code FROM sources ORDER BY source_code")["source_code"].tolist()


@st.cache_data
def load_years() -> list[int]:
    return read_query(
        "SELECT DISTINCT publication_year FROM documents "
        "WHERE publication_year IS NOT NULL ORDER BY publication_year"
    )["publication_year"].astype(int).tolist()


def build_filters(
    topic_ids: list[int],
    sources: list[str],
    years: list[int],
    trls: list[int],
) -> tuple[str, list]:
    clauses = ["dv.topic_id IS NOT NULL", "dv.topic_id != -1"]
    params: list = []
    if topic_ids:
        clauses.append("dv.topic_id IN (" + ",".join("?" for _ in topic_ids) + ")")
        params.extend(topic_ids)
    if sources:
        clauses.append("dv.source_code IN (" + ",".join("?" for _ in sources) + ")")
        params.extend(sources)
    if years:
        clauses.append("dv.publication_year IN (" + ",".join("?" for _ in years) + ")")
        params.extend(years)
    if trls:
        clauses.append("dv.predicted_trl IN (" + ",".join("?" for _ in trls) + ")")
        params.extend(trls)
    return " AND ".join(clauses), params


def filtered_documents(
    topic_ids: list[int],
    sources: list[str],
    years: list[int],
    trls: list[int],
) -> pd.DataFrame:
    where, params = build_filters(topic_ids, sources, years, trls)
    documents = read_query(
        f"""
        SELECT DISTINCT dv.document_id, dv.source_code, dv.publication_year,
               dv.predicted_trl, dv.trl_label, dv.trl_similarity,
               dv.topic_id, dv.topic_label, dv.topic_score, d.title,
               d.title_clean, d.metadata, d.keywords,
               COALESCE(d.pretreated_text, d.abstract, d.title, '') AS document_text
        FROM document_visualization dv
        JOIN documents d ON d.document_id = dv.document_id
        WHERE {where}
        ORDER BY dv.publication_year, dv.document_id
        """,
        tuple(params),
    )
    topic_names = load_topics().set_index("topic_id")["topic_name"]
    documents["topic_name"] = documents["topic_id"].map(topic_names)
    documents["display_title"] = documents.apply(
        lambda row: choose_document_title(
            row["title_clean"], row["metadata"], row["title"]
        ),
        axis=1,
    )
    return documents


def topic_distribution(documents: pd.DataFrame) -> pd.DataFrame:
    distribution = (
        documents.groupby(["topic_id", "topic_name"], as_index=False)["document_id"]
        .nunique()
        .rename(columns={"document_id": "documents"})
        .sort_values("documents", ascending=False)
    )
    distribution["topic_label"] = distribution["topic_name"]
    return distribution


def ordered_topic_names(
    frame: pd.DataFrame, id_column: str = "topic_id", name_column: str = "topic_name"
) -> list[str]:
    return (
        frame[[id_column, name_column]]
        .dropna()
        .drop_duplicates()
        .sort_values(id_column)[name_column]
        .tolist()
    )


def render_topic_explorer(documents: pd.DataFrame) -> None:
    if documents.empty:
        st.info("No documents match the current filters.")
        return

    topics = (
        documents[["topic_id", "topic_name"]]
        .dropna()
        .drop_duplicates()
        .sort_values("topic_id")
        .set_index("topic_id")["topic_name"]
        .to_dict()
    )
    if not topics:
        st.info("No topics are available for the current filters.")
        return

    detail_view = st.radio(
        "Topic detail", ["Topic profile", "TRL & top phrases"], horizontal=True, label_visibility="collapsed"
    )
    if detail_view == "TRL & top phrases":
        render_topic_trl_phrases(documents, topics)
        return

    selected = st.selectbox("Topic to inspect", list(topics), format_func=topics.__getitem__)
    selected_documents = documents[documents["topic_id"].eq(selected)]
    document_count = selected_documents["document_id"].nunique()
    st.caption(f"{document_count} distinct documents in this topic under the current filters.")

    profile_view = st.radio(
        "Topic profile",
        ["Distributions", "Crossed views"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if profile_view == "Distributions":
        render_topic_distributions(selected_documents)
    else:
        render_topic_cross_views(selected_documents)

    st.subheader("Documents in this topic")
    st.dataframe(
        selected_documents[
            [
                "display_title",
                "source_code",
                "publication_year",
                "predicted_trl",
                "topic_score",
                "trl_similarity",
                "document_id",
            ]
        ],
        column_config={
            "display_title": "Title",
            "source_code": "Source",
            "publication_year": st.column_config.NumberColumn("Year", format="%d"),
            "predicted_trl": st.column_config.NumberColumn("Estimated TRL", format="%d"),
            "topic_score": st.column_config.NumberColumn(
                "Topic score", help="Score assigned to this document for the selected topic."
            ),
            "trl_similarity": st.column_config.NumberColumn(
                "TRL similarity", help="Semantic similarity associated with the estimated TRL."
            ),
            "document_id": "Document ID",
        },
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download selected topic documents",
        selected_documents.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"topic_{selected}_documents.csv",
        mime="text/csv",
    )


def prepare_topic_phrase_text(title: str, abstract: str, pretreated: str) -> str:
    title = re.sub(r"\b(?:19|20)\d{2}\b.*$", "", title).strip()
    if len(abstract.strip()) >= 120:
        content = abstract.strip()
    else:
        content = pretreated.strip()
        # PDF extraction often renders the abstract heading as "A B S T R A C T".
        start = re.search(r"\ba\s*b\s*s\s*t\s*r\s*a\s*c\s*t\b\s*[:.]?\s*", content, re.IGNORECASE)
        if start:
            rest = content[start.end():]
            end = re.search(r"(?:^|\s)(?:1\s*[.)]\s*)?introduction\b", rest, re.IGNORECASE)
            if end:
                content = rest[:end.start()].strip()
    if content.casefold().startswith(title.casefold()):
        return content
    return f"{title}\n{content}".strip()


TOPIC_PHRASE_STOP_WORDS = ENGLISH_STOP_WORDS | {
    "abstract", "article", "authors", "author", "copyright", "european", "europe",
    "elsevier", "doi", "journal", "http", "https", "www", "periodic", "reporting",
    "period", "present", "invention", "according", "embodiment", "claim", "claims",
    "fig", "figure", "table", "document", "results", "summary", "objective", "objectives",
    "project", "centre", "sme", "dedicated", "based", "achieving", "optimal", "comprehensive", "review",
}


def topic_phrase_ngrams(text: str) -> list[str]:
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "", text.lower())
    terms = []
    for sentence in re.split(r"[.!?;:]+|\n", text):
        tokens = re.findall(r"(?u)\b[a-z][a-z0-9]{1,}\b", sentence)
        for index in range(len(tokens)):
            for size in (2, 3):
                phrase = tokens[index:index + size]
                if len(phrase) == size and all(word not in TOPIC_PHRASE_STOP_WORDS for word in phrase):
                    terms.append(" ".join(phrase))
    return terms


@st.cache_data
def rank_topic_phrases(topic_id: int) -> dict[str, list[tuple[str, float]]]:
    """Fit TF-IDF to all records assigned to the topic, as in the publication notebook."""
    records = pd.read_sql_query(
        """
        SELECT d.document_id, COALESCE(d.title, '') AS title,
               COALESCE(d.abstract, '') AS abstract, COALESCE(d.pretreated_text, '') AS pretreated_text
        FROM documents d
        JOIN document_topics t ON t.document_id = d.document_id
        WHERE t.topic_id = ?
        """,
        get_connection(),
        params=(topic_id,),
    )
    terms_by_record = [
        topic_phrase_ngrams(prepare_topic_phrase_text(row.title, row.abstract, row.pretreated_text))
        for row in records.itertuples(index=False)
    ]
    if not any(terms_by_record):
        return {}
    # The analyzer receives pre-tokenized n-grams so the same extraction governs the empty-text check.
    vectorizer = TfidfVectorizer(analyzer=list, sublinear_tf=True)
    weights = vectorizer.fit_transform(terms_by_record)
    terms = vectorizer.get_feature_names_out()
    return {
        document_id: sorted(
            ((str(terms[index]), float(score)) for index, score in zip(row.indices, row.data)),
            key=lambda term: (-term[1], term[0]),
        )[:3]
        for document_id, row in zip(records["document_id"], weights)
    }


def topic_trl_phrase_figure(
    documents: pd.DataFrame, phrases: dict[str, list[tuple[str, float]]]
) -> go.Figure:
    rows = documents.sort_values(["publication_year", "source_code", "document_id"]).reset_index(drop=True)
    years = rows["publication_year"].map(lambda year: str(int(year)) if pd.notna(year) else "Unknown")
    sources = rows["source_code"].replace({"Cordis": "CORDIS", "Patent": "Patent", "SD": "Publication"})
    source_colors = {"Cordis": "#0072B2", "Patent": "#C57900", "SD": "#007F68"}
    source_symbols = {"Cordis": "circle", "Patent": "square", "SD": "triangle-up"}
    term_text = []
    hover_text = []
    for row in rows.itertuples(index=False):
        ranked = phrases.get(row.document_id, [])
        term_text.append(
            "<br>".join(f"{index}. {escape(term)}" for index, (term, _) in enumerate(ranked, start=1))
            or "No eligible phrases"
        )
        hover_terms = "<br>".join(f"{escape(term)} ({score:.3f})" for term, score in ranked)
        hover_text.append(f"<b>{escape(row.display_title)}</b><br>{escape(str(row.document_id))}<br>{hover_terms}")

    figure = go.Figure()
    for group, (year, positions) in enumerate(years.groupby(years, sort=False).groups.items()):
        first, last = positions[0], positions[-1]
        if group % 2 == 0:
            figure.add_hrect(
                y0=first - 0.5, y1=last + 0.5, fillcolor="rgba(120,155,185,0.10)",
                line_width=0, layer="below",
            )
        figure.add_annotation(x=0.015, y=(first + last) / 2, text=f"<b>{year}</b>", xanchor="left", showarrow=False)

    level_positions = {level: 0.30 + (level - 1) * 0.026 for level in range(1, 10)}
    for level, position in level_positions.items():
        figure.add_shape(
            type="line", x0=position, x1=position, y0=-0.48, y1=len(rows) - 0.5,
            line=dict(color="rgba(120,155,185,0.38)", width=1), layer="below",
        )
        figure.add_annotation(x=position, y=-0.72, text=str(level), showarrow=False, font=dict(size=10))
    for x, y, header, anchor in [
        (0.015, -1.15, "Year", "left"),
        (0.115, -1.15, "Source", "left"),
        (level_positions[5], -1.28, "Estimated TRL", "center"),
        (0.57, -1.15, "Top 3 TF-IDF n-grams", "left"),
    ]:
        figure.add_annotation(x=x, y=y, text=f"<b>{header}</b>", xanchor=anchor, showarrow=False)

    indices = list(rows.index)
    figure.add_scatter(
        x=[0.115] * len(rows), y=indices, text=sources.tolist(),
        textposition="middle right", mode="text", hoverinfo="skip",
    )
    figure.add_scatter(
        x=[level_positions.get(level) for level in rows["predicted_trl"]], y=indices,
        mode="markers", marker=dict(
            size=10,
            color=rows["source_code"].map(source_colors).fillna("#64748B").tolist(),
            symbol=rows["source_code"].map(source_symbols).fillna("circle").tolist(),
        ),
        customdata=hover_text, hovertemplate="%{customdata}<extra></extra>",
    )
    figure.add_scatter(
        x=[0.57] * len(rows), y=indices, text=term_text, textposition="middle right", mode="text",
        customdata=hover_text, hovertemplate="%{customdata}<extra></extra>",
    )
    figure.update_layout(
        height=max(220, 64 + 56 * len(rows)), margin=dict(l=8, r=8, t=8, b=8),
        showlegend=False, dragmode=False,
        xaxis=dict(range=[0, 1], visible=False, fixedrange=True),
        yaxis=dict(range=[len(rows) - 0.48, -1.65], visible=False, fixedrange=True),
    )
    return figure


def render_topic_trl_phrases(documents: pd.DataFrame, topics: dict[int, str]) -> None:
    default_topic = 21 if 21 in topics else next(iter(topics))
    selected_topics = st.multiselect(
        "Topics to visualize", list(topics), default=[default_topic], format_func=topics.__getitem__,
        help="The paper's maintenance topic T21 appears as T22 in the app.",
    )
    if not selected_topics:
        st.info("Choose at least one topic.")
        return

    st.caption(
        "Each row is a document. Phrases contain two or three words and are ranked by TF-IDF "
        "within the full topic. Filters change which rows are shown. Hover over a marker or phrase for the document title and scores."
    )
    for topic_id in sorted(selected_topics):
        rows = documents[documents["topic_id"].eq(topic_id)]
        st.subheader(topics[topic_id])
        st.plotly_chart(
            topic_trl_phrase_figure(rows, rank_topic_phrases(topic_id)),
            use_container_width=True,
            key=f"topic_trl_phrases_{topic_id}",
            config={"displayModeBar": False},
        )


def render_topic_distributions(selected_documents: pd.DataFrame) -> None:
    dimensions = [
        ("source_code", "Source"),
        ("publication_year", "Publication year"),
        ("predicted_trl", "Estimated TRL"),
    ]
    for column, (dimension, label) in zip(st.columns(len(dimensions)), dimensions):
        with column:
            counts = (
                selected_documents.groupby(dimension)["document_id"]
                .nunique()
                .sort_index()
                .rename("documents")
            )
            if counts.empty:
                st.info(f"No {label.lower()} values are available.")
                continue

            chart = px.bar(
                counts.reset_index(),
                x=dimension,
                y="documents",
                labels={dimension: label, "documents": "Documents"},
            ).update_layout(height=250, margin=dict(l=8, r=8, t=8, b=12))
            chart.update_yaxes(rangemode="tozero")
            if dimension == "predicted_trl":
                chart.update_xaxes(tickmode="linear", tick0=1, dtick=1, range=[0.5, 9.5])
            st.plotly_chart(chart, use_container_width=True, key=f"topic_profile_{dimension}")


def render_topic_cross_views(documents: pd.DataFrame) -> None:
    source_column, score_column = st.columns(2)
    with source_column:
        st.subheader("Source × publication year")
        activity = documents.dropna(subset=["publication_year"])
        if activity.empty:
            st.info("No publication years are available for this topic.")
        else:
            counts = activity.pivot_table(
                index="source_code",
                columns="publication_year",
                values="document_id",
                aggfunc="nunique",
                fill_value=0,
            )
            st.plotly_chart(
                px.imshow(
                    counts,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="Blues",
                    labels={"x": "Publication year", "y": "Source", "color": "Distinct documents"},
                ).update_xaxes(type="category"),
                use_container_width=True,
                key="topic_profile_source_year",
            )

    with score_column:
        st.subheader("Topic score × estimated TRL")
        scored = documents.dropna(subset=["topic_score", "predicted_trl"])
        if scored.empty:
            st.info("No documents have both a topic score and an estimated TRL.")
        else:
            st.plotly_chart(
                px.scatter(
                    scored,
                    x="topic_score",
                    y="predicted_trl",
                    color="source_code",
                    hover_name="display_title",
                    hover_data=["publication_year", "document_id"],
                    opacity=0.75,
                    labels={
                        "topic_score": "Topic assignment score",
                        "predicted_trl": "Estimated TRL",
                        "source_code": "Source",
                        "publication_year": "Publication year",
                        "document_id": "Document ID",
                    },
                ).update_yaxes(tickmode="linear", tick0=1, dtick=1, range=[0.5, 9.5]),
                use_container_width=True,
                key="topic_profile_score_trl",
            )


def render_dashboard(documents: pd.DataFrame, topic_view: str) -> None:
    st.subheader("D1 — Topic landscape")
    distribution = topic_distribution(documents)
    if distribution.empty:
        st.info("No documents match the current filters.")
        return
    fig = px.bar(
        distribution.sort_values("documents"),
        x="documents",
        y="topic_label",
        orientation="h",
        labels={"documents": "Distinct documents", "topic_label": "Topic"},
    )
    st.plotly_chart(fig, use_container_width=True, key="dashboard_topic_distribution")

    left, right = st.columns(2)
    with left:
        st.subheader("Topic × Source")
        source = (
            documents.groupby(["topic_name", "source_code"], as_index=False)["document_id"]
            .nunique()
            .rename(columns={"topic_name": "topic_label", "document_id": "documents"})
        )
        heat = source.pivot(index="topic_label", columns="source_code", values="documents").fillna(0)
        if topic_view == "Separate figure per topic" and len(heat.index) > 1:
            for topic in heat.index:
                st.plotly_chart(
                    px.bar(
                        source[source["topic_label"].eq(topic)],
                        x="source_code",
                        y="documents",
                        title=topic,
                        labels={"source_code": "Source", "documents": "Documents"},
                    ),
                    use_container_width=True,
                    key=f"dashboard_source_{topic}",
                )
        else:
            st.plotly_chart(
                px.imshow(
                    heat,
                    text_auto=True,
                    aspect="auto",
                    labels={"x": "Source", "y": "Topic", "color": "Documents"},
                ),
                use_container_width=True,
                key="dashboard_topic_source",
            )
    with right:
        st.subheader("Topic × Year")
        temporal = (
            documents.groupby(["topic_name", "publication_year"], as_index=False)["document_id"]
            .nunique()
            .rename(columns={"topic_name": "topic_label", "document_id": "documents"})
        )
        if topic_view == "Separate figure per topic" and len(temporal["topic_label"].unique()) > 1:
            for topic in temporal["topic_label"].drop_duplicates():
                st.plotly_chart(
                    px.line(
                        temporal[temporal["topic_label"].eq(topic)],
                        x="publication_year",
                        y="documents",
                        markers=True,
                        title=topic,
                        labels={"documents": "Distinct documents", "publication_year": "Year"},
                    ),
                    use_container_width=True,
                    key=f"dashboard_year_{topic}",
                )
        else:
            st.plotly_chart(
                px.line(
                    temporal,
                    x="publication_year",
                    y="documents",
                    color="topic_label" if topic_view == "Different colors" else None,
                    markers=True,
                    labels={"documents": "Distinct documents", "publication_year": "Year"},
                ),
                use_container_width=True,
                key="dashboard_topic_year",
            )

    st.subheader("D4 — Topic × estimated TRL")
    maturity = (
        documents.groupby(["topic_name", "predicted_trl"], as_index=False)["document_id"]
        .nunique()
        .rename(columns={"topic_name": "topic_label", "document_id": "documents"})
    )
    maturity_heat = maturity.pivot(index="topic_label", columns="predicted_trl", values="documents").fillna(0)
    if topic_view == "Separate figure per topic" and len(maturity_heat.index) > 1:
        for topic in maturity_heat.index:
            topic_maturity = maturity[maturity["topic_label"].eq(topic)]
            st.plotly_chart(
                px.bar(
                    topic_maturity,
                    x="predicted_trl",
                    y="documents",
                    title=topic,
                    labels={"predicted_trl": "Estimated TRL", "documents": "Documents"},
                ),
                use_container_width=True,
                key=f"dashboard_maturity_{topic}",
            )
    else:
        st.plotly_chart(
            px.imshow(
                maturity_heat,
                text_auto=True,
                aspect="auto",
                labels={"x": "Estimated TRL", "y": "Topic", "color": "Documents"},
                color_continuous_scale="Cividis",
            ),
            use_container_width=True,
            key="dashboard_topic_maturity",
        )


def render_relationships(topic_ids: list[int], key_prefix: str = "relationships") -> None:
    st.subheader("Shared-document relationships")
    if len(topic_ids) < 2:
        st.info("Select at least two topics in the sidebar to display relationships.")
        return
    placeholders = ",".join("?" for _ in topic_ids)
    relations = read_query(
        f"""
        SELECT r.topic_a, r.topic_b, r.shared_documents,
               a.topic_label AS topic_a_label, b.topic_label AS topic_b_label
        FROM topic_relations r
        JOIN topics a ON a.topic_id = r.topic_a
        JOIN topics b ON b.topic_id = r.topic_b
        WHERE r.topic_a IN ({placeholders}) AND r.topic_b IN ({placeholders})
        ORDER BY r.shared_documents DESC
        """,
        tuple(topic_ids + topic_ids),
    )
    relations["topic_a_name"] = relations.apply(
        lambda row: format_topic_name(row["topic_a_label"], row["topic_a"]), axis=1
    )
    relations["topic_b_name"] = relations.apply(
        lambda row: format_topic_name(row["topic_b_label"], row["topic_b"]), axis=1
    )
    st.caption("Shared-document counts use the full corpus for the selected topics.")
    if relations.empty:
        st.info("No shared-document relationships are available for these topics.")
        return
    st.dataframe(
        relations[["topic_a_name", "topic_b_name", "shared_documents"]].rename(
            columns={
                "topic_a_name": "Topic A",
                "topic_b_name": "Topic B",
                "shared_documents": "Shared documents",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    matrix = relations.pivot(
        index="topic_a_name", columns="topic_b_name", values="shared_documents"
    ).replace(0, float("nan"))
    matrix = matrix.reindex(
        index=ordered_topic_names(relations, "topic_a", "topic_a_name"),
        columns=ordered_topic_names(relations, "topic_b", "topic_b_name"),
    )
    if not matrix.empty:
        st.plotly_chart(
            px.imshow(
                matrix,
                text_auto=True,
                aspect="auto",
                labels={"x": "Topic B", "y": "Topic A", "color": "Shared documents"},
                color_continuous_scale="Cividis",
            ),
            use_container_width=True,
            key=f"{key_prefix}_shared_documents_matrix",
        )


def build_semantic_edges(
    documents: pd.DataFrame, topic_ids: list[int]
) -> pd.DataFrame:
    """Build topic edges from cosine similarity between TF-IDF topic centroids."""
    corpus = (
        documents[documents["topic_id"].isin(topic_ids)]
        .drop_duplicates(["topic_id", "document_id"])
        .assign(document_text=lambda frame: frame["document_text"].fillna(""))
        .groupby(["topic_id", "topic_name"], as_index=False)["document_text"]
        .agg(" ".join)
    )
    corpus = corpus[corpus["document_text"].str.strip().ne("")]
    if len(corpus) < 2:
        return pd.DataFrame(
            columns=["topic_a_name", "topic_b_name", "cosine_similarity"]
        )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(corpus["document_text"])
    similarities = cosine_similarity(matrix)
    rows = []
    for left, right in combinations(range(len(corpus)), 2):
        rows.append(
            {
                "topic_a_name": corpus.iloc[left]["topic_name"],
                "topic_b_name": corpus.iloc[right]["topic_name"],
                "cosine_similarity": float(similarities[left, right]),
            }
        )
    return pd.DataFrame(rows).sort_values("cosine_similarity", ascending=False)


def render_graph_section(documents: pd.DataFrame, topic_ids: list[int]) -> None:
    st.subheader("Relational and semantic graphs")
    if len(topic_ids) < 2:
        st.info("Select at least two topics in the sidebar to display graphs.")
        return

    placeholders = ",".join("?" for _ in topic_ids)
    relations = read_query(
        f"""
        SELECT r.topic_a, r.topic_b, r.shared_documents, r.lift, r.phi,
               r.fisher_q_bh, a.topic_label AS topic_a_label,
               b.topic_label AS topic_b_label
        FROM topic_relations r
        JOIN topics a ON a.topic_id = r.topic_a
        JOIN topics b ON b.topic_id = r.topic_b
        WHERE r.topic_a IN ({placeholders}) AND r.topic_b IN ({placeholders})
        """,
        tuple(topic_ids + topic_ids),
    )
    relations["topic_a_name"] = relations.apply(
        lambda row: format_topic_name(row["topic_a_label"], row["topic_a"]), axis=1
    )
    relations["topic_b_name"] = relations.apply(
        lambda row: format_topic_name(row["topic_b_label"], row["topic_b"]), axis=1
    )
    graph_tab_relational, graph_tab_semantic = st.tabs(
        ["Relational graph", "Semantic graph"]
    )

    def graph_figure(edges: pd.DataFrame, weight_column: str, title: str) -> go.Figure:
        labels = pd.unique(edges[["topic_a_name", "topic_b_name"]].values.ravel("K")).tolist()
        graph = nx.Graph()
        graph.add_nodes_from(labels)
        graph.add_edges_from(
            (row.topic_a_name, row.topic_b_name)
            for row in edges.itertuples(index=False)
        )
        positions = nx.spring_layout(graph, seed=42, weight=None)
        edge_x: list[float] = []
        edge_y: list[float] = []
        for row in edges.itertuples(index=False):
            x1, y1 = positions[row.topic_a_name]
            x2, y2 = positions[row.topic_b_name]
            edge_x.extend([x1, x2, None])
            edge_y.extend([y1, y2, None])
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(width=1.5, color="#7F7F7F"),
                hoverinfo="skip",
                name="Topic association",
            )
        )
        node_x = [positions[label][0] for label in labels]
        node_y = [positions[label][1] for label in labels]
        degree = {label: 0.0 for label in labels}
        for row in edges.itertuples(index=False):
            weight = abs(float(getattr(row, weight_column)))
            degree[row.topic_a_name] += weight
            degree[row.topic_b_name] += weight
        figure.add_trace(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=[label[:28] for label in labels],
                textposition="middle center",
                customdata=[[label, round(degree[label], 3)] for label in labels],
                hovertemplate="Topic: %{customdata[0]}<br>Weighted degree: %{customdata[1]}<extra></extra>",
                marker=dict(
                    size=[22 + 8 * degree[label] / max(degree.values(), default=1) for label in labels],
                    color="#0072B2",
                    line=dict(width=1, color="white"),
                ),
                name="Topic",
            )
        )
        figure.update_layout(
            title=title,
            showlegend=False,
            height=650,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=10, r=10, t=55, b=10),
        )
        figure.add_annotation(
            text="Node size = weighted degree · edge width = association strength",
            x=0,
            y=-0.08,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=11, color="#555555"),
        )
        return figure

    with graph_tab_relational:
        relational = relations[relations["shared_documents"] > 0].copy()
        st.caption("Edges count documents assigned to both topics in the full corpus.")
        max_edges = len(relational)
        edge_limit = max_edges
        if max_edges > 1:
            edge_limit = st.slider(
                "Maximum relational edges",
                min_value=1,
                max_value=max_edges,
                value=min(25, max_edges),
                key="relational_edge_limit",
            )
        relational = relational.sort_values("shared_documents", ascending=False).head(edge_limit)
        st.dataframe(
            relational[
                ["topic_a_name", "topic_b_name", "shared_documents"]
            ].sort_values("shared_documents", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
        if not relational.empty:
            st.plotly_chart(
                graph_figure(
                    relational,
                    "shared_documents",
                    "Relational graph — shared documents",
                ),
                use_container_width=True,
                key="graph_relational_shared_documents",
            )

    with graph_tab_semantic:
        semantic_all = build_semantic_edges(documents, topic_ids)
        threshold = st.slider(
            "Minimum cosine similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.15,
            step=0.01,
            key="semantic_cosine_threshold",
        )
        max_neighbours = len(topic_ids) - 1
        top_k = max_neighbours
        if max_neighbours > 1:
            top_k = st.slider(
                "Maximum semantic neighbours per topic",
                min_value=1,
                max_value=max_neighbours,
                value=min(3, max_neighbours),
                key="semantic_top_k",
            )
        candidate_edges = pd.concat(
            [
                semantic_all.assign(
                    source_topic=semantic_all["topic_a_name"],
                    neighbour=semantic_all["topic_b_name"],
                ),
                semantic_all.assign(
                    source_topic=semantic_all["topic_b_name"],
                    neighbour=semantic_all["topic_a_name"],
                ),
            ],
            ignore_index=True,
        )
        candidate_edges = candidate_edges.sort_values(
            ["source_topic", "cosine_similarity"], ascending=[True, False]
        )
        candidate_edges = candidate_edges.groupby("source_topic", as_index=False).head(top_k)
        semantic = candidate_edges[
            candidate_edges["cosine_similarity"] >= threshold
        ].copy()
        semantic["edge_key"] = semantic.apply(
            lambda row: tuple(sorted((row["topic_a_name"], row["topic_b_name"]))),
            axis=1,
        )
        semantic = semantic.drop_duplicates("edge_key").drop(columns="edge_key")
        st.caption("Nodes are topics; edges connect topics whose TF-IDF text centroids exceed the selected cosine-similarity threshold. The table is sorted by similarity.")
        st.dataframe(
            semantic[
                [
                    "topic_a_name",
                    "topic_b_name",
                    "cosine_similarity",
                ]
            ].sort_values("cosine_similarity", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
        if not semantic.empty:
            st.plotly_chart(
                graph_figure(
                    semantic,
                    "cosine_similarity",
                    "Semantic graph — TF-IDF cosine similarity",
                ),
                use_container_width=True,
                key="graph_semantic_associations",
            )
        else:
            st.info("No semantic edges meet the selected cosine-similarity threshold.")


def render_integrated_view(documents: pd.DataFrame) -> None:
    st.subheader("Integrated view — Time × Topic × Source × TRL")
    integrated = (
        documents.groupby(
            ["publication_year", "topic_name", "source_code", "predicted_trl"], as_index=False
        )["document_id"]
        .nunique()
        .rename(columns={"topic_name": "topic_label", "document_id": "documents"})
        .dropna(subset=["publication_year", "predicted_trl"])
    )
    st.plotly_chart(
        px.scatter(
            integrated,
            x="publication_year",
            y="predicted_trl",
            size="documents",
            color="source_code",
            hover_data=["topic_label", "documents"],
            labels={"publication_year": "Year", "predicted_trl": "Estimated TRL"},
        ),
        use_container_width=True,
        key="integrated_time_topic_source_trl",
    )


def render_additional_views(documents: pd.DataFrame) -> None:
    st.subheader("Additional visualizations")
    if documents.empty:
        st.info("No documents match the current filters.")
        return

    left, right = st.columns(2)
    with left:
        st.markdown("#### Documentary activity by source and year")
        source_year = (
            documents.groupby(["publication_year", "source_code"], as_index=False)["document_id"]
            .nunique()
            .rename(columns={"document_id": "documents"})
        )
        st.plotly_chart(
            px.bar(
                source_year,
                x="publication_year",
                y="documents",
                color="source_code",
                barmode="stack",
                labels={"publication_year": "Year", "documents": "Distinct documents"},
            ),
            use_container_width=True,
            key="additional_source_year",
        )
    with right:
        st.markdown("#### Estimated TRL distribution")
        trl_distribution = (
            documents.groupby(["source_code", "predicted_trl"], as_index=False)["document_id"]
            .nunique()
            .rename(columns={"document_id": "documents"})
        )
        st.plotly_chart(
            px.bar(
                trl_distribution,
                x="predicted_trl",
                y="documents",
                color="source_code",
                barmode="group",
                labels={"predicted_trl": "Estimated TRL", "documents": "Distinct documents"},
            ),
            use_container_width=True,
            key="additional_trl_distribution",
        )

    st.markdown("#### Topic score distribution")
    score_data = documents.dropna(subset=["topic_score"]).copy()
    if not score_data.empty:
        score_data["topic_label"] = score_data["topic_name"]
        st.plotly_chart(
            px.box(
                score_data,
                x="topic_label",
                y="topic_score",
                color="source_code",
                points="outliers",
                labels={"topic_score": "Topic score", "topic_label": "Topic"},
            ).update_layout(xaxis_tickangle=-45),
            use_container_width=True,
            key="additional_topic_score",
        )

    st.markdown("#### Topic coverage overview")
    coverage = topic_distribution(documents)
    coverage["topic"] = coverage["topic_label"].str.slice(0, 45)
    st.plotly_chart(
        px.treemap(
            coverage,
            path=["topic"],
            values="documents",
            color="documents",
            color_continuous_scale="Blues",
            labels={"documents": "Distinct documents"},
        ),
        use_container_width=True,
        key="additional_topic_coverage",
    )


def render_legacy_views(documents: pd.DataFrame, topic_ids: list[int]) -> None:
    """Reproduce the main exploratory plots from the earlier notebooks."""
    st.subheader("Historical exploratory visualizations")
    if documents.empty:
        st.info("No documents match the current filters.")
        return

    st.markdown("#### Topic × time × estimated TRL")
    temporal = documents.dropna(
        subset=["publication_year", "predicted_trl", "topic_name"]
    ).copy()
    if not temporal.empty:
        temporal["topic_score"] = temporal["topic_score"].fillna(0.12)
        temporal["topic_name"] = temporal["topic_name"].str.slice(0, 32)
        st.plotly_chart(
            px.scatter(
                temporal,
                x="publication_year",
                y="predicted_trl",
                facet_col="topic_name",
                facet_col_wrap=3,
                color="source_code",
                size="topic_score",
                size_max=18,
                hover_data=["document_id", "title", "topic_score"],
                labels={
                    "publication_year": "Year",
                    "predicted_trl": "Estimated TRL",
                    "source_code": "Source",
                    "topic_name": "Topic",
                },
                title="Temporal positioning of documents by estimated TRL",
            ).update_yaxes(range=[0.5, 9.5], dtick=1),
            use_container_width=True,
            key="historical_topic_time_trl",
        )

    st.markdown("#### Document–keyword relational network")
    keyword_rows: list[tuple[str, str]] = []
    for row in documents[["document_id", "keywords"]].drop_duplicates().itertuples(index=False):
        if not isinstance(row.keywords, str):
            continue
        terms = {
            re.sub(r"\s+", " ", term.strip().lower())
            for term in re.split(r"[;,|]", row.keywords)
            if term.strip()
        }
        keyword_rows.extend((str(row.document_id), term) for term in terms)

    keyword_counts = Counter(term for _, term in keyword_rows)
    selected_keywords = {
        term for term, count in keyword_counts.most_common(30) if count >= 2
    }
    keyword_edges = [
        (document_id, term)
        for document_id, term in keyword_rows
        if term in selected_keywords
    ]
    if not keyword_edges:
        st.info("No reusable keyword links are available for the current filters.")
    else:
        node_labels = list(dict.fromkeys([doc for doc, _ in keyword_edges] + list(selected_keywords)))
        document_nodes = [node for node in node_labels if node not in selected_keywords]
        keyword_nodes = [node for node in node_labels if node in selected_keywords]
        positions = {}
        for index, node in enumerate(document_nodes):
            angle = 2 * pi * index / max(len(document_nodes), 1)
            positions[node] = (-0.55 + 0.18 * cos(angle), 0.9 * sin(angle))
        for index, node in enumerate(keyword_nodes):
            angle = 2 * pi * index / max(len(keyword_nodes), 1)
            positions[node] = (0.55 + 0.18 * cos(angle), 0.9 * sin(angle))

        edge_x: list[float] = []
        edge_y: list[float] = []
        for document_id, term in keyword_edges:
            edge_x.extend([positions[document_id][0], positions[term][0], None])
            edge_y.extend([positions[document_id][1], positions[term][1], None])
        figure = go.Figure(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(width=0.6, color="#C9D3DC"),
                hoverinfo="skip",
            )
        )
        for nodes, color, label in [
            (document_nodes, "#7E9BCB", "Documents"),
            (keyword_nodes, "#2A9D8F", "Keywords"),
        ]:
            figure.add_trace(
                go.Scatter(
                    x=[positions[node][0] for node in nodes],
                    y=[positions[node][1] for node in nodes],
                    mode="markers+text" if label == "Keywords" else "markers",
                    text=[node[:26] for node in nodes] if label == "Keywords" else None,
                    textposition="top center",
                    marker=dict(size=10 if label == "Documents" else 14, color=color),
                    name=label,
                    customdata=[[node] for node in nodes],
                    hovertemplate=f"{label[:-1]}: %{{customdata[0]}}<extra></extra>",
                )
            )
        figure.update_layout(
            title="Document–keyword relational network",
            height=700,
            showlegend=True,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=10, r=10, t=55, b=10),
        )
        st.caption("Showing the 30 most frequent keywords with at least two document links.")
        st.plotly_chart(figure, use_container_width=True, key="historical_document_keyword")

    st.markdown("#### Intra-model thematic association network")
    st.caption(
        "The current reproducible version uses shared-document edges; this replaces "
        "the earlier Jaccard-edge exploratory plot."
    )
    render_relationships(topic_ids, key_prefix="historical_relationships")


def render_personalized_visualization(documents: pd.DataFrame) -> None:
    """Build an interactive chart from user-selected dimensions."""
    st.subheader("Personalized visualization")
    if documents.empty:
        st.info("No documents match the current filters.")
        return

    topic_options = (
        documents[["topic_id", "topic_name"]]
        .drop_duplicates()
        .sort_values("topic_id")
    )
    default_topic_ids = topic_options["topic_id"].tolist()[:2]
    topic_documents = {
        topic_id: set(
            documents.loc[documents["topic_id"].eq(topic_id), "document_id"]
        )
        for topic_id in topic_options["topic_id"]
    }
    best_pair = max(
        combinations(topic_options["topic_id"].tolist(), 2),
        key=lambda pair: len(topic_documents[pair[0]] & topic_documents[pair[1]]),
        default=None,
    )
    if best_pair and len(topic_documents[best_pair[0]] & topic_documents[best_pair[1]]) > 0:
        default_topic_ids = list(best_pair)
    selected_ids = st.multiselect(
        "Topics to display",
        topic_options["topic_id"].tolist(),
        default=default_topic_ids,
        format_func=lambda value: topic_options.loc[
            topic_options.topic_id.eq(value), "topic_name"
        ].iloc[0],
        key="personalized_topics",
    )
    data = documents[documents["topic_id"].isin(selected_ids)].copy()
    if data.empty:
        st.info("Select at least one topic.")
        return

    topic_order = ordered_topic_names(data)
    dimension_labels = {
        "Topic": "topic_name",
        "Year": "publication_year",
        "Source": "source_code",
        "Estimated TRL": "predicted_trl",
    }
    chart_type = st.selectbox(
        "Plot type",
        ["Bar", "Line", "Scatter", "Heatmap"],
        key="personalized_plot_type",
    )
    x_label = st.selectbox(
        "X dimension",
        list(dimension_labels),
        index=1 if chart_type in {"Line", "Scatter"} else 0,
        key="personalized_x_dimension",
    )
    x_column = dimension_labels[x_label]

    if chart_type == "Scatter":
        numeric_dimensions = {
            "Year": "publication_year",
            "Estimated TRL": "predicted_trl",
            "Topic score": "topic_score",
        }
        y_label = st.selectbox(
            "Y dimension",
            list(numeric_dimensions),
            index=1,
            key="personalized_y_dimension",
        )
        y_column = numeric_dimensions[y_label]
        scatter_data = data.dropna(subset=[x_column, y_column]).copy()
        if scatter_data.empty:
            st.info("The selected dimensions have no complete observations.")
            return
        figure = px.scatter(
            scatter_data,
            x=x_column,
            y=y_column,
            color="topic_name",
            category_orders={"topic_name": topic_order},
            symbol="source_code",
            hover_data=["document_id", "title", "topic_score"],
            labels={
                x_column: x_label,
                y_column: y_label,
                "topic_name": "Topic",
                "source_code": "Source",
            },
            title=f"{y_label} by {x_label}",
        )
    elif chart_type == "Heatmap":
        y_label = st.selectbox(
            "Y dimension",
            [label for label in dimension_labels if label != x_label],
            key="personalized_heatmap_y_dimension",
        )
        y_column = dimension_labels[y_label]
        grouped = (
            data.groupby([x_column, y_column], dropna=False)["document_id"]
            .nunique()
            .reset_index(name="documents")
        )
        matrix = grouped.pivot(index=y_column, columns=x_column, values="documents").fillna(0)
        if x_column == "topic_name":
            matrix = matrix.reindex(columns=topic_order)
        if y_column == "topic_name":
            matrix = matrix.reindex(index=topic_order)
        if matrix.empty:
            st.info("The selected dimensions have no complete observations.")
            return
        figure = px.imshow(
            matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            labels={"x": x_label, "y": y_label, "color": "Distinct documents"},
            title=f"Document count — {y_label} × {x_label}",
        )
    else:
        group_columns = [x_column]
        if x_column != "topic_name":
            group_columns.append("topic_name")
        aggregation = (
            data.groupby(group_columns, dropna=False)["document_id"]
            .nunique()
            .reset_index(name="documents")
            .dropna(subset=[x_column])
        )
        color_column = "topic_name" if x_column != "topic_name" else None
        if chart_type == "Bar":
            figure = px.bar(
                aggregation,
                x=x_column,
                y="documents",
                color=color_column,
                category_orders={"topic_name": topic_order},
                barmode="group",
                labels={
                    x_column: x_label,
                    "documents": "Distinct documents",
                    "topic_name": "Topic",
                },
                title=f"Distinct documents by {x_label}",
            )
        else:
            if x_column == "topic_name":
                aggregation = aggregation.set_index(x_column).reindex(topic_order).reset_index()
            figure = px.line(
                aggregation,
                x=x_column,
                y="documents",
                color=color_column,
                category_orders={"topic_name": topic_order},
                markers=True,
                labels={
                    x_column: x_label,
                    "documents": "Distinct documents",
                    "topic_name": "Topic",
                },
                title=f"Distinct documents by {x_label}",
            )

    figure.update_layout(legend_title_text="Topic", height=650)
    st.plotly_chart(figure, use_container_width=True, key="personalized_visualization")

    st.markdown("#### Shared-document topic-score heatmap", help="Select at least two topics above.")
    st.caption(
        "Rows are documents assigned to every selected topic; cells show the topic "
        "score. Documents are sorted in ascending order by the selected topic score."
    )
    if len(selected_ids) < 2:
        st.info("Select at least two topics to display shared documents.")
        return

    selected_topic_names = (
        topic_options[topic_options["topic_id"].isin(selected_ids)]
        .set_index("topic_id")["topic_name"]
        .to_dict()
    )
    shared_documents = data[data["topic_id"].isin(selected_ids)].copy()
    topic_document_sets = {
        topic_id: set(
            shared_documents.loc[
                shared_documents["topic_id"].eq(topic_id), "document_id"
            ]
        )
        for topic_id in selected_ids
    }
    shared_ids = set.intersection(
        *(topic_document_sets[topic_id] for topic_id in selected_ids)
    )
    shared_documents = shared_documents[
        shared_documents["document_id"].isin(shared_ids)
    ].drop_duplicates(["document_id", "topic_id"])
    if shared_documents.empty:
        st.info("No documents are assigned to all selected topics.")
        return

    sort_topic_id = st.selectbox(
        "Sort shared documents by topic score",
        selected_ids,
        format_func=lambda value: selected_topic_names[value],
        key="personalized_heatmap_sort_topic",
    )
    score_matrix = shared_documents.pivot_table(
        index="document_id",
        columns="topic_id",
        values="topic_score",
        aggfunc="max",
    ).reindex(columns=sorted(selected_ids))
    sort_values = score_matrix[sort_topic_id].fillna(float("inf"))
    score_matrix = score_matrix.loc[sort_values.sort_values(ascending=True).index]
    score_matrix.columns = [
        selected_topic_names[topic_id] for topic_id in score_matrix.columns
    ]
    document_labels = (
        shared_documents[["document_id", "display_title"]]
        .drop_duplicates("document_id")
        .set_index("document_id")
        .reindex(score_matrix.index)["display_title"]
        .fillna("Untitled document")
        .map(lambda title: str(title)[:90])
    )
    score_matrix.index = [
        f"{document_id} — {document_labels.loc[document_id]}"
        for document_id in score_matrix.index
    ]
    st.plotly_chart(
        px.imshow(
            score_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="Cividis",
            labels={
                "x": "Topic",
                "y": "Document",
                "color": "Topic score",
            },
            title=f"Shared documents sorted by {selected_topic_names[sort_topic_id]} score",
        ),
        use_container_width=True,
        key="personalized_shared_document_topic_scores",
    )


def render_corpus_overview(topic_labels: dict[int, str]) -> None:
    source_counts = read_query(
        "SELECT source_code, COUNT(*) AS records FROM documents GROUP BY source_code"
    ).set_index("source_code")["records"]
    coverage = read_query(
        """
        SELECT COUNT(DISTINCT dt.document_id) AS documents, COUNT(*) AS assignments
        FROM document_topics dt
        JOIN topics t ON t.topic_id = dt.topic_id
        WHERE t.is_outlier = 0
        """
    ).iloc[0]
    st.subheader("Railway freight corpus")
    st.markdown(
        f"The corpus contains **{source_counts.sum():,} railway freight records** from three sources: "
        f"**{source_counts.get('Patent', 0):,} patents**, "
        f"**{source_counts.get('SD', 0):,} scientific publications** and "
        f"**{source_counts.get('Cordis', 0):,} CORDIS project records**. "
        f"BERTopic identified **{len(topic_labels):,} topics**. "
        f"**{coverage['documents']:,} records** received at least one topic, yielding "
        f"**{coverage['assignments']:,} document–topic assignments**. "
        "The same record can contribute to several topics."
    )
    render_scope_sankey(topic_labels)


def render_scope_sankey(topic_labels: dict[int, str]) -> None:
    # These are the curated correspondences from the paper's visual demonstrator.
    scope_topics = {
        "Digital Automatic Coupling": (8, 20, 24),
        "Hydrogen Propulsion": (3, 26),
        "Battery-electric propulsion": (0, 26),
        "Autonomous Train Operation": (1,),
        "Predictive Maintenance": (5, 17, 21),
        "Condition Monitoring & IoT": (5, 17, 18, 19, 23, 28),
        "Automated Freight Terminal": (29, 30),
        "Digital Twin": (4, 11, 34, 35),
    }
    scope_palette = ("#557EA4", "#4A908B", "#BA893C", "#87749D", "#AE6867", "#719152", "#A58666", "#6C9DB4")
    scope_colors = dict(zip(scope_topics, scope_palette))
    counts = read_query(
        """
        SELECT topic_id, COUNT(DISTINCT document_id) AS records
        FROM document_topics
        GROUP BY topic_id
        """
    ).set_index("topic_id")["records"]
    links = [
        (scope, topic, int(counts[topic]))
        for scope, topics in scope_topics.items()
        for topic in topics
        if topic in topic_labels and topic in counts.index
    ]
    st.subheader("Initial scopes and identified topics")
    st.caption(
        "Each ribbon represents a selected correspondence and is weighted by the topic’s "
        "full-corpus record count. Topics linked to multiple scopes repeat their count on each ribbon."
    )
    if not links:
        st.info("No scope–topic correspondences are available.")
        return

    scopes = [scope for scope in scope_topics if any(link[0] == scope for link in links)]
    topics = sorted({topic for _, topic, _ in links})
    node_index = {node: index for index, node in enumerate([*scopes, *topics])}
    height = max(300, 110 + 24 * len(topics))
    pad = 9
    flow_height = 1 - (max(len(scopes), len(topics)) - 1) * pad / (height - 55)
    total_weight = sum(weight for _, _, weight in links)

    def centers(weights: list[int]) -> list[float]:
        if len(weights) == 1:
            return [0.5]
        gap = (1 - flow_height) / (len(weights) - 1)
        positions = []
        current_top = 0.0
        for weight in weights:
            node_height = weight * flow_height / total_weight
            positions.append(current_top + node_height / 2)
            current_top += node_height + gap
        return positions

    left_weights = [sum(weight for name, _, weight in links if name == scope) for scope in scopes]
    right_weights = [sum(weight for _, node, weight in links if node == topic) for topic in topics]
    left_x, right_x = 0.28, 0.69
    left_y, right_y = centers(left_weights), centers(right_weights)
    short_topics = [shorten(topic_labels[topic], width=42, placeholder="…") for topic in topics]
    link_colors = []
    for scope, _, _ in links:
        rgb = tuple(int(scope_colors[scope][index:index + 2], 16) for index in (1, 3, 5))
        link_colors.append(f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.38)")

    figure = go.Figure(
        go.Sankey(
            arrangement="fixed",
            node=dict(
                x=[left_x] * len(scopes) + [right_x] * len(topics),
                y=left_y + right_y,
                label=[""] * len(node_index),
                customdata=[*scopes, *(topic_labels[topic] for topic in topics)],
                hovertemplate="%{customdata}<extra></extra>",
                color=[scope_colors[scope] for scope in scopes] + ["#A0AAB5"] * len(topics),
                pad=pad, thickness=9, line=dict(width=0),
            ),
            link=dict(
                source=[node_index[scope] for scope, _, _ in links],
                target=[node_index[topic] for _, topic, _ in links],
                value=[weight for _, _, weight in links],
                color=link_colors,
                customdata=[f"{escape(scope)} → {escape(topic_labels[topic])}" for scope, topic, _ in links],
                hovertemplate="%{customdata}<br>Records in topic: %{value}<extra></extra>",
            ),
        )
    )
    for labels, positions, x, anchor in (
        (scopes, left_y, left_x - 0.016, "right"),
        (short_topics, right_y, right_x + 0.016, "left"),
    ):
        for label, y in zip(labels, positions):
            figure.add_annotation(
                x=x, y=1 - y, xref="paper", yref="paper", xanchor=anchor, text=escape(label), showarrow=False
            )
    for heading, x in (("Initial scopes", 0.01), ("Identified topics", right_x + 0.02)):
        figure.add_annotation(
            x=x, y=1.04, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
            text=f"<b>{heading}</b>", showarrow=False,
        )
    figure.update_layout(height=height, margin=dict(l=10, r=10, t=43, b=12), font=dict(size=11))
    st.plotly_chart(figure, use_container_width=True, key="overview_scope_sankey")


def render_landscape_views(documents: pd.DataFrame) -> None:
    distribution = topic_distribution(documents)
    if distribution.empty:
        st.info("No documents match the current filters.")
        return

    st.subheader("Documents by topic")
    preview_size = 12
    show_all_topics = False
    if len(distribution) > preview_size:
        show_all_topics = st.checkbox(f"Show all {len(distribution)} topics", key="overview_show_all_topics")
    visible_topics = distribution if show_all_topics else distribution.head(preview_size)
    st.plotly_chart(
        px.bar(
            visible_topics.sort_values("documents"),
            x="documents",
            y="topic_label",
            orientation="h",
            labels={"documents": "Distinct documents", "topic_label": "Topic"},
        ).update_layout(
            height=max(260, 90 + 26 * len(visible_topics)),
            margin=dict(t=10, b=40),
            yaxis_title=None,
        ),
        use_container_width=True,
        key="landscape_topic_prevalence",
    )
    st.caption("Each bar counts distinct documents. A document can belong to several topics.")

    topic_order = ordered_topic_names(documents)
    source = (
        documents.groupby(["topic_name", "source_code"], as_index=False)["document_id"]
        .nunique()
        .rename(columns={"topic_name": "topic", "document_id": "documents"})
    )
    left, right = st.columns(2)
    with left:
        st.markdown("#### Topic × source counts")
        heat = source.pivot(index="topic", columns="source_code", values="documents").reindex(
            index=topic_order
        ).fillna(0)
        st.plotly_chart(
            px.imshow(
                heat,
                text_auto=True,
                aspect="auto",
                labels={"x": "Source", "y": "Topic", "color": "Distinct documents"},
                color_continuous_scale="Blues",
            ),
            use_container_width=True,
            key="landscape_topic_source",
        )
    with right:
        st.markdown("#### Relative source composition")
        composition = source.copy()
        composition["share"] = composition["documents"] / composition.groupby("topic")["documents"].transform("sum")
        st.plotly_chart(
            px.bar(
                composition,
                x="topic",
                y="share",
                color="source_code",
                category_orders={"topic": topic_order},
                barmode="stack",
                labels={"topic": "Topic", "share": "Share of topic documents", "source_code": "Source"},
            ).update_layout(yaxis_tickformat=".0%", xaxis_tickangle=-45),
            use_container_width=True,
            key="landscape_source_composition",
        )


def render_temporal_views(documents: pd.DataFrame) -> None:
    st.subheader("Temporal evolution and emergence")
    temporal = (
        documents.dropna(subset=["publication_year"])
        .groupby(["publication_year", "topic_name"], as_index=False)["document_id"]
        .nunique()
        .rename(columns={"document_id": "documents", "topic_name": "topic"})
    )
    if temporal.empty:
        st.info("No publication years are available.")
        return

    time_view = st.radio(
        "Temporal view", ["Trajectories", "Topic × year"], horizontal=True, label_visibility="collapsed"
    )
    if time_view == "Topic × year":
        topic_order = ordered_topic_names(documents.dropna(subset=["publication_year"]))
        matrix = temporal.pivot(index="topic", columns="publication_year", values="documents")
        matrix = matrix.reindex(index=topic_order).fillna(0)
        st.plotly_chart(
            px.imshow(
                matrix,
                aspect="auto",
                color_continuous_scale="Blues",
                labels={"x": "Publication year", "y": "Topic", "color": "Distinct documents"},
            ).update_xaxes(type="category").update_layout(height=max(360, 100 + 20 * len(matrix))),
            use_container_width=True,
            key="temporal_topic_year_matrix",
        )
        return

    st.markdown("#### Topic trajectories")
    st.caption("Markers show the observed annual counts. Smoothed lines guide the eye between observations.")
    st.plotly_chart(
        px.line(
            temporal,
            x="publication_year",
            y="documents",
            color="topic",
            category_orders={"topic": ordered_topic_names(documents.dropna(subset=["publication_year"]))},
            markers=True,
            line_shape="spline",
            labels={"publication_year": "Year", "documents": "Distinct documents", "topic": "Topic"},
        ).update_traces(line_smoothing=0.65).update_yaxes(rangemode="tozero"),
        use_container_width=True,
        key="temporal_topic_trajectories",
    )

    source_year = (
        documents.dropna(subset=["publication_year"])
        .groupby(["publication_year", "source_code"], as_index=False)["document_id"]
        .nunique()
        .rename(columns={"document_id": "documents"})
    )
    st.markdown("#### Documentary activity by source")
    st.plotly_chart(
        px.area(
            source_year,
            x="publication_year",
            y="documents",
            color="source_code",
            labels={"publication_year": "Year", "documents": "Distinct documents", "source_code": "Source"},
        ),
        use_container_width=True,
        key="temporal_source_activity",
    )

    recent_years = sorted(temporal["publication_year"].unique())[-3:]
    previous_years = sorted(temporal["publication_year"].unique())[:-3]
    if previous_years and recent_years:
        recent = temporal[temporal["publication_year"].isin(recent_years)].groupby("topic")["documents"].sum()
        previous = temporal[temporal["publication_year"].isin(previous_years)].groupby("topic")["documents"].sum()
        emergence = pd.DataFrame({"recent_documents": recent, "previous_documents": previous}).fillna(0)
        emergence["recent_share"] = emergence["recent_documents"] / max(len(recent_years), 1)
        emergence["previous_share"] = emergence["previous_documents"] / max(len(previous_years), 1)
        emergence["growth"] = emergence["recent_share"] - emergence["previous_share"]
        emergence = emergence.reset_index().sort_values("growth", ascending=False).head(15)
        st.markdown("#### Recent activity signal")
        st.caption("Activity signal = mean annual topic-document count in the last three years minus the mean annual count in all preceding years; exploratory, not a forecast.")
        st.plotly_chart(
            px.bar(
                emergence.sort_values("growth"),
                x="growth",
                y="topic",
                orientation="h",
                color="growth",
                color_continuous_scale="Cividis",
                labels={"growth": "Change in average annual volume", "topic": "Topic"},
            ),
            use_container_width=True,
            key="temporal_emergence_signal",
        )


def render_maturity_views(documents: pd.DataFrame) -> None:
    st.subheader("Maturity and TRL profiles")
    st.caption("TRL values are semantic evidence candidates, not verified maturity measurements.")
    maturity = documents.dropna(subset=["predicted_trl"]).copy()
    if maturity.empty:
        st.info("No TRL observations are available.")
        return
    maturity["topic"] = maturity["topic_name"]
    topic_order = ordered_topic_names(maturity)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Estimated TRL distribution within each topic")
        st.caption("Each box summarizes the median, interquartile range and outliers of document-level estimated TRL values for a topic.")
        st.plotly_chart(
            px.box(
                maturity,
                x="topic",
                y="predicted_trl",
                color="topic",
                category_orders={"topic": topic_order},
                points="outliers",
                labels={"topic": "Topic", "predicted_trl": "Estimated TRL"},
            ).update_layout(showlegend=False, xaxis_tickangle=-45).update_traces(
                marker_color="#0072B2"
            ),
            use_container_width=True,
            key="maturity_topic_box",
        )
    with right:
        st.markdown("#### Topic volume × estimated TRL")
        st.caption("Each point is a topic: X = distinct documents, Y = mean estimated TRL across its documents, color = median estimated TRL.")
        profile = maturity.groupby("topic", as_index=False).agg(
            documents=("document_id", "nunique"),
            mean_trl=("predicted_trl", "mean"),
            median_trl=("predicted_trl", "median"),
        )
        st.plotly_chart(
            px.scatter(
                profile,
                x="documents",
                y="mean_trl",
                size="documents",
                color="median_trl",
                hover_data=["topic", "median_trl"],
                color_continuous_scale="Cividis",
                labels={"documents": "Distinct documents", "mean_trl": "Mean estimated TRL", "median_trl": "Median estimated TRL"},
            ),
            use_container_width=True,
            key="maturity_volume_mean_trl",
        )

    st.markdown("#### Topic × TRL profile")
    st.caption("Each row sums to 100%; cells show the percentage of documents in a topic assigned to each estimated TRL.")
    counts = maturity.groupby(["topic", "predicted_trl"], as_index=False)["document_id"].nunique()
    counts = counts.rename(columns={"document_id": "documents"})
    counts["share"] = counts["documents"] / counts.groupby("topic")["documents"].transform("sum")
    matrix = counts.pivot(index="topic", columns="predicted_trl", values="share").reindex(
        index=topic_order
    ).fillna(0)
    st.plotly_chart(
        px.imshow(
            matrix,
            text_auto=".0%",
            aspect="auto",
            zmin=0,
            zmax=1,
            color_continuous_scale="Cividis",
            labels={"x": "Estimated TRL", "y": "Topic", "color": "% of topic documents by TRL"},
        ),
        use_container_width=True,
        key="maturity_normalized_heatmap",
    )


def render_source_maturity(documents: pd.DataFrame) -> None:
    st.subheader("Estimated TRL by source")
    counts = (
        documents.dropna(subset=["predicted_trl"])
        .groupby(["source_code", "predicted_trl"], as_index=False)["document_id"]
        .nunique()
        .rename(columns={"document_id": "documents"})
    )
    if counts.empty:
        st.info("No TRL observations are available.")
        return

    counts["share"] = counts["documents"] / counts.groupby("source_code")["documents"].transform("sum")
    counts["level"] = counts["predicted_trl"].astype(int).astype(str)
    st.caption("Each bar shows the share of distinct documents with an estimated TRL within a source.")
    st.plotly_chart(
        px.bar(
            counts,
            x="source_code",
            y="share",
            color="level",
            barmode="stack",
            category_orders={"level": [str(level) for level in range(1, 10)]},
            hover_data={"documents": True, "share": ":.1%"},
            labels={
                "source_code": "Source",
                "share": "Share of documents",
                "level": "Estimated TRL",
                "documents": "Distinct documents",
            },
        ).update_yaxes(tickformat=".0%"),
        use_container_width=True,
        key="maturity_by_source",
    )


def render_evidence_coverage(documents: pd.DataFrame) -> None:
    st.subheader("Documentary coverage by topic")
    if documents.empty:
        st.info("No documents match the current filters.")
        return

    profile = documents.groupby(["topic_id", "topic_name"], as_index=False).agg(
        documents=("document_id", "nunique"),
        sources=("source_code", "nunique"),
        years=("publication_year", "nunique"),
        trl_levels=("predicted_trl", "nunique"),
    ).sort_values("topic_id")
    st.caption("Each point represents a topic. Its size shows document count and its color shows the number of estimated TRL levels present.")
    st.plotly_chart(
        px.scatter(
            profile,
            x="sources",
            y="years",
            size="documents",
            color="trl_levels",
            hover_name="topic_name",
            hover_data=["documents"],
            opacity=0.7,
            color_continuous_scale="Cividis",
            labels={
                "sources": "Number of sources",
                "years": "Number of publication years",
                "documents": "Distinct documents",
                "trl_levels": "Estimated TRL levels",
            },
        ).update_xaxes(dtick=1).update_yaxes(dtick=1),
        use_container_width=True,
        key="advanced_evidence_coverage",
    )


def render_quality_views(documents: pd.DataFrame) -> None:
    st.subheader("Topic assignment quality and coverage")
    st.caption("These views describe multi-label topic coverage and assignment structure, not model accuracy.")
    if documents.empty:
        st.info("No documents match the current filters.")
        return

    per_document = documents.groupby("document_id").agg(
        topic_count=("topic_id", "nunique"),
        strongest_score=("topic_score", "max"),
    ).reset_index()
    st.markdown("#### Number of topics assigned per document")
    st.plotly_chart(
        px.histogram(
            per_document,
            x="topic_count",
            nbins=max(int(per_document["topic_count"].max()), 1),
            labels={"topic_count": "Number of assigned topics", "count": "Documents"},
        ),
        use_container_width=True,
        key="quality_topics_per_document",
    )

    matrix = documents.pivot_table(
        index="document_id",
        columns="topic_name",
        values="topic_score",
        aggfunc="max",
        fill_value=0,
    ).reindex(columns=ordered_topic_names(documents), fill_value=0)
    if not matrix.empty:
        st.markdown("#### Document × topic assignment matrix")
        st.plotly_chart(
            px.imshow(
                matrix,
                aspect="auto",
                color_continuous_scale="Blues",
                labels={"x": "Topic", "y": "Document", "color": "Topic score"},
            ),
            use_container_width=True,
            key="quality_document_topic_matrix",
        )


def render_text_views(documents: pd.DataFrame) -> None:
    st.subheader("Text content and characteristic terms")
    st.caption("Terms are ranked by TF-IDF within topic-level text aggregates; higher values indicate greater topic specificity.")
    text = documents.dropna(subset=["document_text", "topic_name"]).copy()
    text = text[text["document_text"].str.strip().ne("")]
    if text.empty:
        st.info("No text is available for the selected documents.")
        return

    corpus = text.groupby("topic_name")["document_text"].agg(" ".join)
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=1.0 if len(corpus) == 1 else 0.95,
    )
    matrix = vectorizer.fit_transform(corpus)
    terms = vectorizer.get_feature_names_out()
    rows = []
    for row_index, topic in enumerate(corpus.index):
        scores = matrix[row_index].toarray().ravel()
        for term_index in scores.argsort()[-8:][::-1]:
            rows.append({"topic": topic, "term": terms[term_index], "tfidf": scores[term_index]})
    terms_df = pd.DataFrame(rows)
    st.markdown("#### Characteristic TF-IDF terms by topic")
    st.plotly_chart(
        px.bar(
            terms_df.sort_values(["topic", "tfidf"]),
            x="tfidf",
            y="term",
            color="topic",
            facet_col="topic",
            facet_col_wrap=3,
            category_orders={"topic": ordered_topic_names(text)},
            orientation="h",
            labels={"tfidf": "Mean TF-IDF", "term": "Term", "topic": "Topic"},
        ),
        use_container_width=True,
        key="text_characteristic_terms",
    )

    st.markdown("#### Topic–keyword network")
    keyword_data = text[["topic_name", "keywords"]].dropna().copy()
    keyword_data["keyword"] = keyword_data["keywords"].str.split(r"[;,|]")
    keyword_data = keyword_data.explode("keyword")
    keyword_data["keyword"] = keyword_data["keyword"].astype(str).str.strip().str.lower()
    keyword_data = keyword_data[keyword_data["keyword"].ne("")]
    top_keywords = keyword_data["keyword"].value_counts().head(25).index
    keyword_data = keyword_data[keyword_data["keyword"].isin(top_keywords)]
    network_counts = keyword_data.groupby(["topic_name", "keyword"], as_index=False).size()
    st.dataframe(
        network_counts.sort_values("size", ascending=False).rename(
            columns={"topic_name": "Topic", "keyword": "Keyword", "size": "Documents"}
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_evidence(documents: pd.DataFrame) -> None:
    st.subheader("TRL evidence passages")
    if documents.empty:
        st.info("No documents match the current filters.")
        return
    document_ids = documents["document_id"].drop_duplicates().tolist()
    placeholders = ",".join("?" for _ in document_ids)
    evidence = read_query(
        f"""
        SELECT p.document_id, p.matched_trl, p.matched_label, p.similarity,
               p.retrieval_rank, p.passage
        FROM trl_evidence_passages p
        WHERE p.document_id IN ({placeholders})
          AND p.retrieval_rank IS NOT NULL
        ORDER BY p.similarity DESC
        LIMIT 500
        """,
        tuple(document_ids),
    )
    st.caption("The passages are semantic evidence candidates, not verified maturity proof.")
    st.dataframe(evidence, use_container_width=True, hide_index=True)
    st.download_button(
        "Download evidence passages",
        evidence.to_csv(index=False).encode("utf-8-sig"),
        file_name="filtered_trl_evidence_passages.csv",
        mime="text/csv",
    )


# Community Cloud can add a repository link to the app header and viewer badge.
st.html(
    """
    <style>
    [data-iced-hide-fork] {
        display: none !important;
    }

    #GithubIcon,
    a:has(#GithubIcon),
    button:has(#GithubIcon) {
        visibility: hidden !important;
        pointer-events: none !important;
    }

    /* The deployed toolbar uses a button callback for its icon-only GitHub action. */
    [data-testid="stToolbarActionButton"]:has([data-testid="stToolbarActionButtonIcon"].st-emotion-cache-1ftcr2x),
    [data-testid="stToolbarActionButton"]:has(button[aria-label*="github" i], button[title*="github" i]),
    [data-testid="stHeader"] a[href*="github.com/"],
    [data-testid="stToolbar"] a[href*="github.com/"],
    [data-testid="stAppViewerBadge"] a[href*="github.com/"],
    a[href*="github.com/melklr/Topic-exploration-" i] {
        display: none !important;
    }
    </style>
    <script>
    (() => {
        const observerKey = Symbol.for("iced.toolbarForkObserver");
        window[observerKey]?.disconnect();

        const updateForkVisibility = () => {
            for (const action of document.querySelectorAll('[data-testid="stToolbarActionButton"]')) {
                const label = action.querySelector('[data-testid="stToolbarActionButtonLabel"]');
                const isFork = label?.textContent.trim().toLowerCase() === "fork";
                action.toggleAttribute("data-iced-hide-fork", isFork);
            }
        };

        const header = document.querySelector('[data-testid="stHeader"]');
        const observer = new MutationObserver(updateForkVisibility);
        observer.observe(header ?? document.body, {childList: true, subtree: true, characterData: true});
        window[observerKey] = observer;
        updateForkVisibility();
    })();
    </script>
    """,
    unsafe_allow_javascript=True,
)

st.title("ICED · Technology explorer")

try:
    topics = load_topics()
    sources = load_sources()
    years = load_years()
except Exception as error:
    st.error(str(error))
    st.stop()

view = st.radio(
    "Explore",
    ["Overview", "Trends", "Maturity", "Relations", "Topic & documents", "Advanced"],
    horizontal=True,
    label_visibility="collapsed",
)

view_introductions = {
    "Overview": (
        "Explore how the initial railway freight scopes relate to the topics identified in the corpus. "
        "The charts below the Sankey show topic prevalence and source composition for the current filters."
    ),
    "Trends": (
        "Track how the volume of records linked to each topic changes across publication years. "
        "Use the trajectories to compare patterns or the matrix to read year-by-year counts."
    ),
    "Maturity": (
        "Compare document-level Technology Readiness Level (TRL) estimates by topic or source. "
        "Open Evidence passages to see the text retrieved for the maturity descriptors."
    ),
    "Relations": (
        "Explore which topics share records and which use similar language. "
        "The shared-document counts cover the full corpus for the selected topics. "
        "The semantic graph uses the records in the current selection."
    ),
    "Topic & documents": (
        "Choose a topic to see its documents and their distribution by source, year and estimated TRL. "
        "Open TRL & top phrases to compare the terms and maturity estimates of documents across one or more topics."
    ),
    "Advanced": (
        "Build a chart across selected dimensions or examine term profiles, assignment scores and documentary coverage."
    ),
}
st.markdown(view_introductions[view])

with st.expander("Filters"):
    topic_labels = topics.set_index("topic_id")["topic_name"].to_dict()
    selected_topic_ids = st.multiselect(
        "Topics", list(topic_labels), format_func=topic_labels.__getitem__, placeholder="All topics"
    )
    source_column, year_column, trl_column = st.columns(3)
    selected_sources = source_column.multiselect("Sources", sources, placeholder="All sources")
    selected_years = year_column.multiselect("Years", years, placeholder="All years")
    selected_trls = trl_column.multiselect("Estimated TRL", list(range(1, 10)), placeholder="All levels")

documents = filtered_documents(selected_topic_ids, selected_sources, selected_years, selected_trls)
active_filters = [
    label
    for label, selection in (
        ("Topics", selected_topic_ids),
        ("Sources", selected_sources),
        ("Years", selected_years),
        ("Estimated TRL", selected_trls),
    )
    if selection
]
corpus_summary = (
    f"Corpus · Documents: {documents['document_id'].nunique()} · "
    f"Topics: {documents['topic_id'].nunique()} · Sources: {documents['source_code'].nunique()}"
)
if active_filters:
    corpus_summary += " · Filtered by " + ", ".join(active_filters)
st.caption(corpus_summary)

if view == "Overview":
    render_corpus_overview(topic_labels)
    render_landscape_views(documents)
elif view == "Trends":
    render_temporal_views(documents)
elif view == "Maturity":
    maturity_view = st.radio(
        "Maturity view", ["TRL profiles", "By source", "Evidence passages"], horizontal=True, label_visibility="collapsed"
    )
    if maturity_view == "TRL profiles":
        render_maturity_views(documents)
    elif maturity_view == "By source":
        render_source_maturity(documents)
    else:
        render_evidence(documents)
elif view == "Relations":
    relation_topic_ids = selected_topic_ids or list(topic_labels)
    relations_view = st.radio(
        "Relations view", ["Graphs", "Shared-document matrix"], horizontal=True, label_visibility="collapsed"
    )
    if relations_view == "Graphs":
        render_graph_section(documents, relation_topic_ids)
    else:
        render_relationships(relation_topic_ids)
elif view == "Topic & documents":
    render_topic_explorer(documents)
else:
    advanced_views = {
        "Custom chart": render_personalized_visualization,
        "Text & keywords": render_text_views,
        "Topic quality": render_quality_views,
        "Integrated view": render_integrated_view,
        "Evidence coverage": render_evidence_coverage,
    }
    advanced_view = st.selectbox("Visualization", list(advanced_views))
    advanced_views[advanced_view](documents)
