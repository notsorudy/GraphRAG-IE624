"""GraphRAG demo (Step 12).

Run:  streamlit run app.py

Benchmark questions replay from the LLM cache, so they work with zero API quota.
Typed-in questions need live quota (Gemini for question entities, Groq/Cerebras for answers).
"""
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from graphrag.config import ROOT
from graphrag.generation import GCFG, answer, graph_facts
from graphrag.llm import AllRoutesFailed
from graphrag.qa_metrics import score_answer
from graphrag.retrieval import Retriever

st.set_page_config(page_title="GraphRAG demo", page_icon="🕸️", layout="wide")

CORPORA = {
    "twowiki": "2WikiMultiHopQA (100 questions)",
    "musique_dev": "MuSiQue dev (20 questions)",
    "hotpotqa_dev": "HotpotQA dev (20 questions)",
    "arxiv100": "arXiv: RAG + knowledge graphs (100 abstracts)",
}
ARXIV_EXAMPLES = [
    "Which methods combine knowledge graphs with retrieval-augmented generation?",
    "What is GraphRAG and which papers build on it?",
    "Which benchmarks are used to evaluate knowledge-graph-based RAG?",
]
TYPE_COLORS = {"PERSON": "#4e79a7", "CREATIVE_WORK": "#f28e2b", "ORGANIZATION": "#59a14f",
               "LOCATION": "#76b7b2", "EVENT": "#edc948", "AWARD": "#b07aa1", "CONCEPT": "#9c755f",
               "METHOD": "#ff9da7", "DATASET": "#bab0ac", "OTHER": "#cccccc"}
SYSTEMS = {"none": "LLM alone", "vector": "Vector RAG", "khop": "GraphRAG (k-hop)"}


@st.cache_resource(show_spinner="Loading graph, chunks and embedding model ...")
def get_retriever(corpus: str) -> Retriever:
    R = Retriever(corpus)
    _ = R.chunk_vecs, R.name_index, R.simple_graph
    return R


@st.cache_data
def load_questions(corpus: str):
    p = ROOT / "data" / "processed" / corpus / "questions.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


@st.cache_data
def load_summary(corpus: str):
    p = ROOT / "outputs" / "qa" / f"{corpus}_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def graph_html(R: Retriever, seeds: dict, gold_docs: set, hops: int = 1, max_nodes: int = 60) -> str:
    """Interactive sub-graph: seed entities (big, red border) + neighbours over relation edges."""
    keep, frontier = list(seeds), list(seeds)
    for _ in range(hops):
        nxt = []
        for n in frontier:
            for m in R.relation_adj[n]:
                if m not in keep and len(keep) < max_nodes:
                    keep.append(m)
                    nxt.append(m)
        frontier = nxt
    keep_set = set(keep)
    net = Network(height="640px", width="100%", directed=True, bgcolor="#ffffff", cdn_resources="remote")
    for n in keep:
        d = R.G.nodes[n]
        in_gold = any(R.chunk_by_id[c]["doc_id"] in gold_docs for c in d["chunk_ids"] if c in R.chunk_by_id)
        attrs = "\n".join(f"{k}: {v}" for k, v in list(d["attributes"].items())[:6])
        title = f"{d['name']} [{d['type']}]\n{(d['descriptions'] or [''])[0]}\n{attrs}"
        if d["aliases"]:
            title += f"\naliases: {', '.join(d['aliases'][:5])}"
        fill = TYPE_COLORS.get(d["type"], "#ccc")
        border = "#d62728" if n in seeds else ("#2ca02c" if in_gold else fill)
        net.add_node(n, label=d["name"][:40], title=title, size=24 if n in seeds else 14,
                     borderWidth=4 if n in seeds else (3 if in_gold else 1),
                     color={"background": fill, "border": border,
                            "highlight": {"background": fill, "border": "#000"}},
                     font={"size": 18 if n in seeds else 14, "color": "#111",
                           "bold": n in seeds})
    for u, v, e in R.G.edges(data=True):
        if e["kind"] == "relation" and u in keep_set and v in keep_set:
            net.add_edge(u, v, label=e["label"], title=(e["descriptions"] or [""])[0], arrows="to")
    net.set_options(json.dumps({
        "nodes": {"shape": "dot", "scaling": {"label": {"enabled": False, "drawThreshold": 1}}},
        "edges": {"font": {"size": 11, "align": "middle", "color": "#555"}, "color": "#9a9a9a",
                  "smooth": {"type": "continuous"}},
        "physics": {"barnesHut": {"gravitationalConstant": -4000, "springLength": 120,
                                  "avoidOverlap": 0.3},
                    "stabilization": {"iterations": 300, "fit": True}},
        "interaction": {"hover": True, "navigationButtons": True, "zoomView": True},
    }))
    return net.generate_html()


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🕸️ GraphRAG")
st.sidebar.caption("IE-624 · Akshat Sharma, Rudraksh Sharma")
corpus = st.sidebar.selectbox("Corpus", list(CORPORA), format_func=CORPORA.get)
questions = load_questions(corpus)
mode = st.sidebar.radio("Question", ["Benchmark question", "Ask your own"] if questions else ["Ask your own"])
if mode == "Benchmark question":
    types = ["all"] + sorted({q["type"] for q in questions})
    t = st.sidebar.selectbox("Question type", types)
    pool = [q for q in questions if t == "all" or q["type"] == t]
    q = st.sidebar.selectbox("Pick one", pool, format_func=lambda x: x["question"][:90])
    question, gold, gold_docs = q["question"], [q["answer"], *q.get("answer_aliases", [])], set(q["gold_doc_ids"])
else:
    default = ARXIV_EXAMPLES[0] if corpus == "arxiv100" else ""
    if corpus == "arxiv100":
        default = st.sidebar.selectbox("Example", ARXIV_EXAMPLES)
    question = st.sidebar.text_area("Your question", default, height=100)
    gold, gold_docs = None, set()
    st.sidebar.info("Custom questions need live API quota.")
hops = st.sidebar.slider("Graph view: hops around question entities", 1, 2, 1)
systems = st.sidebar.multiselect("Systems", list(SYSTEMS), default=list(SYSTEMS), format_func=SYSTEMS.get)

summary = load_summary(corpus)
if summary:
    with st.sidebar.expander("Benchmark results (Exact Match)"):
        for s, v in summary.items():
            st.write(f"**{SYSTEMS.get(s, s)}**: EM {v['em']:.2f} · Acc {v['acc']:.2f} (n={v['n']})")

# ------------------------------------------------------------------ main
st.title("Graph-based Retrieval-Augmented Generation")
st.markdown(f"**Question:** {question}" + (f"  \n**Gold answer:** {gold[0]}" if gold else ""))
if not st.button("Run", type="primary") and "ran" not in st.session_state:
    st.info("Pick a question in the sidebar and press **Run**.")
    st.stop()
st.session_state["ran"] = True
if not question.strip():
    st.stop()

R = get_retriever(corpus)
with st.spinner("Finding the question's entities and linking them to the graph ..."):
    try:
        seeds = R._seeds(question)
    except AllRoutesFailed:
        st.error("No API quota left for entity extraction - try a benchmark question (served from cache).")
        st.stop()
mentions, seed_nodes = seeds
st.markdown("**Entities in the question:** " + (", ".join(f"`{m}`" for m in mentions) or "none") +
            "  →  **linked graph nodes:** " +
            (", ".join(f"`{R.G.nodes[n]['name']}`" for n in seed_nodes) or "none (falls back to vector)"))

cols = st.columns(len(systems) or 1)
results = {}
for col, s in zip(cols, systems):
    with col:
        st.subheader(SYSTEMS[s])
        try:
            with st.spinner("Answering ..."):
                a = answer(s, question, R, seeds if s == "khop" else None)
            results[s] = a
            verdict = ""
            if gold:
                sc = score_answer(a["answer"], gold)
                verdict = " ✅" if sc["acc"] else " ❌"
            st.markdown(f"### {a['answer'] or '—'}{verdict}")
            st.caption(f"{a['model']} via {a['provider']}")
        except AllRoutesFailed:
            st.warning("API quota exhausted for answering. Retrieval is still shown below.")
            if s != "none":
                ranked, _ = R.retrieve(s, question, GCFG["k"], seeds if s == "khop" else None)
                results[s] = {"retrieved": [c for c, _ in ranked], "citations": []}
        if s != "none" and s in results:
            ret, cites = results[s]["retrieved"], set(results[s]["citations"])
            n_gold = len({R.chunk_by_id[c]["doc_id"] for c in ret} & gold_docs)
            if gold_docs:
                st.write(f"Gold paragraphs retrieved: **{n_gold}/{len(gold_docs)}**")
            for i, c in enumerate(ret, 1):
                ch = R.chunk_by_id[c]
                tag = ("⭐ " if ch["doc_id"] in gold_docs else "") + ("📌 " if c in cites else "")
                with st.expander(f"[{i}] {tag}{ch['title']}"):
                    st.write(ch["text"])
st.caption("⭐ gold paragraph (from the benchmark)   📌 cited by the model in its answer")

st.divider()
st.subheader("Knowledge-graph neighbourhood of the question")
if seed_nodes:
    components.html(graph_html(R, seed_nodes, gold_docs, hops), height=660, scrolling=False)
    legend = " ".join(f"<span style='color:{c}'>●</span> {t.title().replace('_', ' ')}"
                      for t, c in TYPE_COLORS.items())
    st.markdown(f"<small>Big node with red ring: entity named in the question · green ring: entity from a "
                f"gold paragraph · hover a node for its description, attributes and aliases<br>{legend}</small>",
                unsafe_allow_html=True)
else:
    st.write("No graph entities linked for this question.")
with st.expander("Graph facts given to GraphRAG", expanded=True):
    facts = graph_facts(R, seed_nodes, GCFG["max_graph_facts"]) if seed_nodes else []
    st.code("\n".join(facts) or "(none)", language=None)

with st.sidebar.expander("Graph statistics"):
    ents = sum(1 for _, d in R.G.nodes(data=True) if d["kind"] == "entity")
    rels = sum(1 for *_, d in R.G.edges(data=True) if d["kind"] == "relation")
    st.write(f"{ents:,} entities · {rels:,} relations · {len(R.chunks):,} chunks")
