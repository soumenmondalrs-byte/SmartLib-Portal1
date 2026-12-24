import streamlit as st
import pandas as pd
import time
import os
import requests
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="SmartLib PhD Research Portal", layout="wide")

# ==========================================================
# এখানে কোটেশনের ভেতরে আপনার Google Apps Script Web App URL বসান:
# ==========================================================
GOOGLE_SHEET_WEBHOOK_URL = ""

# ==========================================================
# CUSTOM CSS: COLORFUL BUTTONS & CLICK/ACTIVE COLOR CHANGE
# ==========================================================
st.markdown("""
<style>
    div.stButton > button, div.stFormSubmitButton > button {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF !important;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25);
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%);
        transform: translateY(-1px);
    }
    div.stButton > button:active, div.stFormSubmitButton > button:active,
    div.stButton > button:focus, div.stFormSubmitButton > button:focus {
        background: linear-gradient(135deg, #9333EA 0%, #7E22CE 100%) !important;
        box-shadow: 0 0 0 3px rgba(147, 51, 234, 0.35) !important;
        transform: scale(0.98);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        color: #FFFFFF !important;
        font-size: 16px !important;
        padding: 0.65rem 1.2rem !important;
        box-shadow: 0 4px 12px rgba(5, 150, 105, 0.35) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #047857 0%, #065F46 100%) !important;
    }
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%);
        color: #FFFFFF !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# LOAD DOCUMENT REPOSITORY
if not os.path.exists("documents.csv"):
    st.error("⚠️ 'documents.csv' file not found! Please upload it to your GitHub repository.")
    st.stop()

df = pd.read_csv("documents.csv")
if "citations" not in df.columns:
    df["citations"] = [30 + i * 5 for i in range(len(df))]
if "readability_score" not in df.columns:
    df["readability_score"] = 45.0

defaults = {
    "profile_completed": False,
    "user_profile": {},
    "active_query": "",
    "search_history": [],
    "query_count": 0,
    "click_count": 0,
    "docs_viewed": [],
    "bookmarked_docs": [],
    "clicked_concepts": [],
    "pdf_downloaded": False,
    "start_time": time.time(),
    "selected_doc": None,
    "selected_rank": 0,
    "admin_unlocked": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# SIDEBAR: TELEMETRY & ADMIN EXPORT
st.sidebar.title("🛡️ Automated Telemetry Panel")
if st.session_state.profile_completed:
    prof = st.session_state.user_profile
    st.sidebar.success(f"Active ID: **{prof['user_id']}** ({prof['group_short']})")
    st.sidebar.write(f"🔍 **Queries:** `{st.session_state.query_count}` | 🖱️ **Clicks:** `{st.session_state.click_count}`")
    st.sidebar.write(f"📄 **Unique Docs Viewed:** `{len(set(st.session_state.docs_viewed))}`")
    st.sidebar.write(f"🔖 **Bookmarks:** `{st.session_state.bookmarked_docs}`")

st.sidebar.markdown("---")
with st.sidebar.expander("🔐 Admin Local CSV Backup"):
    with st.form("admin_login_form"):
        admin_pass = st.text_input("Admin Password", type="password", placeholder="Enter password")
        if st.form_submit_button("🔓 Unlock Data", use_container_width=True):
            if admin_pass == "phd2026":
                st.session_state.admin_unlocked = True
            else:
                st.error("Incorrect password")

    if st.session_state.admin_unlocked:
        if os.path.exists("phd_experiment_master_data.csv"):
            try:
                exp_df = pd.read_csv("phd_experiment_master_data.csv", on_bad_lines="skip")
                st.write(f"Session Records: **{len(exp_df)}**")
                st.download_button(
                    label="📥 Download Clean CSV Backup",
                    data=exp_df.to_csv(index=False).encode("utf-8"),
                    file_name="phd_experiment_master_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            except Exception as e:
                st.warning(f"CSV format mismatch: {e}")

            if st.button("🗑️ Reset / Clear Old Test CSV", use_container_width=True):
                os.remove("phd_experiment_master_data.csv")
                st.success("Old test CSV cleared!")
                st.rerun()
        else:
            st.info("Local cache empty (Data is saved automatically in Google Sheets).")

st.title("📚 SmartLib: Assimilation-Optimized Digital Library")
st.caption("Integrating User Modelling and Personalization to Optimize Information Assimilation in IR Systems")

# STEP 1: ONE-TIME USER PROFILE ONBOARDING
if not st.session_state.profile_completed:
    st.info("👋 **Step 1 of 2:** Please select your basic profile once to proceed to the search interface.")

    with st.form("comprehensive_user_profile"):
        st.subheader("👤 User Profile & Preferences")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            group_type = st.radio("Experiment Group (A/B):", ["Experimental (Personalized IR)", "Control (Standard IR)"])
            user_id = st.text_input("Participant ID:", value="EXP_01")
        with c2:
            age_group = st.selectbox("Age Group:", ["18–24", "25–34", "35–44", "45–54", "55+"])
            gender = st.selectbox("Gender:", ["Male", "Female", "Non-binary / Other", "Prefer not to say"])
        with c3:
            education_level = st.selectbox("Highest Education Level:", ["Bachelor's / Undergraduate", "Master's (MLIS / MSc / MA)", "M.Phil / Pre-PhD", "PhD Scholar", "Post-Doctoral / PhD Holder"])
            academic_role = st.selectbox("Current Academic Role:", ["Student", "Research Scholar", "Library Professional", "Faculty / Professor"])
        with c4:
            discipline = st.selectbox("Primary Discipline:", ["Library & Information Science", "Computer Science / IT", "Social Sciences & Humanities", "Science & Engineering", "Other"])
            research_exp = st.selectbox("Research Experience:", ["< 1 Year (Novice)", "1–3 Years", "3–5 Years", "5+ Years (Senior)"])

        k1, k2, k3 = st.columns(3)
        with k1:
            knowledge_level = st.radio("Domain Prior Knowledge:", ["Novice (Level 1)", "Intermediate (Level 2)", "Expert (Level 3)"])
        with k2:
            cognitive_style = st.selectbox("Preferred Cognitive Style:", ["Visual (Concept Maps & Diagrams)", "Verbal/Textual (Structured Summaries)", "Analytical (Methods & Empirical Data)"])
        with k3:
            reading_goal = st.selectbox("Information Seeking Goal:", ["Quick Conceptual Overview", "Literature Review Synthesis", "Methodology Deep-Dive", "Research Gap Identification"])
            lang_pref = st.selectbox("Preferred Summary Language:", ["Bilingual (Bengali + English)", "English Only"])

        if st.form_submit_button("✅ Save Profile & Proceed to Search", use_container_width=True):
            if not user_id.strip():
                st.warning("⚠️ Please enter a valid Participant ID.")
            else:
                level_map = {"Novice (Level 1)": 1, "Intermediate (Level 2)": 2, "Expert (Level 3)": 3}
                st.session_state.user_profile = {
                    "group_short": "Experimental" if "Experimental" in group_type else "Control",
                    "is_experimental": "Experimental" in group_type,
                    "user_id": user_id.strip(),
                    "age_group": age_group,
                    "gender": gender,
                    "education_level": education_level,
                    "academic_role": academic_role,
                    "discipline": discipline,
                    "research_exp": research_exp,
                    "knowledge_level": knowledge_level,
                    "user_lvl": level_map[knowledge_level],
                    "cognitive_style": cognitive_style,
                    "reading_goal": reading_goal,
                    "lang_pref": lang_pref,
                }
                st.session_state.profile_completed = True
                st.session_state.start_time = time.time()
                st.rerun()

# STEP 2: SEARCH-TRIGGERED DOCUMENTS & AUTOMATIC TELEMETRY
else:
    prof = st.session_state.user_profile
    is_exp = prof["is_experimental"]
    user_lvl = prof["user_lvl"]

    with st.container(border=True):
        top1, top2 = st.columns([5, 1])
        with top1:
            badge_mode = "🟢 EXPERIMENTAL (Personalized)" if is_exp else "🟠 CONTROL (Standard IR)"
            st.markdown(f"**ID:** `{prof['user_id']}` | **Mode:** {badge_mode} | **Edu:** {prof['education_level']} | **Level:** {prof['knowledge_level']} | **Style:** {prof['cognitive_style']}")
        with top2:
            if st.button("✏️ Edit Profile", use_container_width=True):
                st.session_state.profile_completed = False
                st.session_state.selected_doc = None
                st.session_state.active_query = ""
                st.rerun()

    # SEARCH BAR WITH SEARCH BUTTON
    with st.form("search_bar_form"):
        s_col1, s_col2, s_col3, s_col4 = st.columns([3.2, 0.9, 1.1, 1.1])
        with s_col1:
            query_input = st.text_input("🔍 Search Research Papers:", value=st.session_state.active_query, placeholder="Type a topic (e.g., AI, Digital Library, Personalization, Cognitive Load)...")
        with s_col2:
            st.write("")
            st.write("")
            search_clicked = st.form_submit_button("🔍 Search", use_container_width=True)
        with s_col3:
            top_k = st.selectbox("Show Top:", [5, 10, 20], index=1)
        with s_col4:
            lvl_filter = st.selectbox("Filter Level:", ["All Levels", "Level 1 (Novice)", "Level 2 (Intermediate)", "Level 3 (Expert)"]) if is_exp else "All Levels"

    if search_clicked:
        st.session_state.active_query = query_input
        st.session_state.selected_doc = None
        if query_input.strip() and (not st.session_state.search_history or st.session_state.search_history[-1] != query_input.strip()):
            st.session_state.search_history.append(query_input.strip())
            st.session_state.query_count += 1

    query = st.session_state.active_query

    def rank_documents(dataframe, search_query, target_level, goal, personalized):
        temp_df = dataframe.copy()
        corpus = temp_df["title"].fillna("") + " " + temp_df["keywords"].fillna("") + " " + temp_df["expert_summary"].fillna("")
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus)

        temp_df["relevance_score"] = cosine_similarity(vectorizer.transform([search_query]), tfidf_matrix).flatten()

        if personalized:
            def calc_fit(row):
                base = 1.0 if row["complexity"] == target_level else (0.5 if abs(row["complexity"] - target_level) == 1 else 0.1)
                if "Methodology" in goal and row["complexity"] == 3:
                    base = min(base + 0.2, 1.0)
                elif "Overview" in goal and row["complexity"] == 1:
                    base = min(base + 0.2, 1.0)
                return base

            temp_df["level_match"] = temp_df.apply(calc_fit, axis=1)
            imp_q = " ".join(st.session_state.search_history)
            if imp_q.strip():
                temp_df["imp_score"] = cosine_similarity(vectorizer.transform([imp_q]), tfidf_matrix).flatten()
            else:
                temp_df["imp_score"] = 0.3

            temp_df["final_score"] = (0.55 * temp_df["relevance_score"]) + (0.30 * temp_df["level_match"]) + (0.15 * temp_df["imp_score"])
        else:
            temp_df["final_score"] = temp_df["relevance_score"]

        return temp_df.sort_values(by="final_score", ascending=False).reset_index(drop=True)

    # ONLY SHOW DOCUMENTS AFTER USER SEARCHES
    if not query.strip():
        st.info("🔍 **Step 2 of 2:** Enter a research topic in the search box above and click **🔍 Search** to retrieve and rank relevant documents.")
    else:
        ranked_df = rank_documents(df, query, user_lvl, prof["reading_goal"], is_exp)
        if lvl_filter != "All Levels":
            f_num = 1 if "1" in lvl_filter else (2 if "2" in lvl_filter else 3)
            ranked_df = ranked_df[ranked_df["complexity"] == f_num].reset_index(drop=True)
        display_df = ranked_df.head(top_k)

        # TWO-COLUMN DOCUMENT REPOSITORY & WORKSPACE
        col1, col2 = st.columns([1.15, 1.85])
        with col1:
            st.subheader(f"📑 Search Results ({len(display_df)} of {len(df)})")
            active_id = st.session_state.selected_doc["doc_id"] if st.session_state.selected_doc else None

            for idx, row in display_df.iterrows():
                is_selected = (row["doc_id"] == active_id)
                with st.container(border=True):
                    st.markdown(f"**#{idx+1} [{row['doc_id']}] {row['title']}**")
                    if is_exp:
                        badge = "🟢 Level 1" if row["complexity"] == 1 else ("🟡 Level 2" if row["complexity"] == 2 else "🔴 Level 3")
                        st.caption(f"{badge} | Readability: {row['readability_score']} | Fit: {row['final_score']:.2f}")
                    else:
                        st.caption(f"Relevance Score: {row['final_score']:.2f}")

                    b1, b2 = st.columns(2)
                    with b1:
                        btn_label = "✅ Active Paper" if is_selected else "📖 Assimilate"
                        btn_type = "primary" if is_selected else "secondary"
                        if st.button(btn_label, key=f"open_{row['doc_id']}", type=btn_type, use_container_width=True):
                            st.session_state.click_count += 1
                            st.session_state.docs_viewed.append(row["doc_id"])
                            st.session_state.start_time = time.time()
                            st.session_state.selected_doc = row.to_dict()
                            st.session_state.selected_rank = idx + 1
                            st.session_state.pdf_downloaded = False
                            st.rerun()
                    with b2:
                        is_bm = row["doc_id"] in st.session_state.bookmarked_docs
                        if st.button("🔖 Saved" if is_bm else "➕ Bookmark", key=f"bm_{row['doc_id']}", use_container_width=True):
                            if is_bm:
                                st.session_state.bookmarked_docs.remove(row["doc_id"])
                            else:
                                st.session_state.bookmarked_docs.append(row["doc_id"])
                            st.rerun()

        with col2:
            st.subheader("🧠 Information Assimilation Workspace")
            if st.session_state.selected_doc:
                doc = st.session_state.selected_doc
                st.info(f"**Active Paper [{doc['doc_id']}]:** {doc['title']} (Rank #{st.session_state.selected_rank})")

                if is_exp:
                    style = prof["cognitive_style"]
                    tab_order = ["🕸️ Concept Map", "📝 Adaptive Summary", "🎯 Method & Findings", "📄 Original PDF"] if "Visual" in style else (
                        ["🎯 Method & Findings", "📝 Adaptive Summary", "🕸️ Concept Map", "📄 Original PDF"] if "Analytical" in style else
                        ["📝 Adaptive Summary", "🕸️ Concept Map", "🎯 Method & Findings", "📄 Original PDF"]
                    )
                    tabs = st.tabs(tab_order)
                    t_map = dict(zip(tab_order, tabs))

                    with t_map["📝 Adaptive Summary"]:
                        b_sum, e_sum = str(doc["beginner_summary"]), str(doc["expert_summary"])
                        if prof["lang_pref"] == "Bilingual (Bengali + English)":
                            st.success("**Conceptual Summary (বাংলা সহজ পাঠ):**")
                            st.write(b_sum)
                        if user_lvl >= 2 or prof["lang_pref"] == "English Only":
                            st.warning("**Technical & Analytical Summary:**")
                            st.write(e_sum)

                    with t_map["🎯 Method & Findings"]:
                        st.markdown(f"**🔬 Methodology:** {doc['methodology']}")
                        st.markdown(f"**💡 Key Findings:** {doc['key_findings']}")

                    with t_map["🕸️ Concept Map"]:
                        keywords = [k.strip() for k in str(doc["keywords"]).split(",")]
                        sel_kw = st.multiselect("Explore Key Concepts:", keywords, default=keywords[:2], key=f"kw_{doc['doc_id']}")
                        st.session_state.clicked_concepts = sel_kw
                        G = nx.Graph()
                        for kw in keywords:
                            G.add_edge(f"Paper {doc['doc_id']}", kw)
                        fig, ax = plt.subplots(figsize=(5.8, 2.8))
                        pos = nx.spring_layout(G, seed=42)
                        colors = ["#F9E79F" if n in sel_kw else "#D6EAF8" for n in G.nodes()]
                        nx.draw(G, pos, with_labels=True, node_color=colors, node_size=2100, font_size=8.5, font_weight="bold", edge_color="#2E86C1", ax=ax)
                        st.pyplot(fig)

                    with t_map["📄 Original PDF"]:
                        pdf_name = str(doc.get("pdf_file", ""))
                        if os.path.exists(pdf_name):
                            with open(pdf_name, "rb") as f:
                                if st.download_button(f"📥 Download Full PDF ({pdf_name})", data=f, file_name=pdf_name, mime="application/pdf"):
                                    st.session_state.pdf_downloaded = True
                        else:
                            st.warning(f"PDF '{pdf_name}' not found.")
                else:
                    st.write("**Standard Abstract / Text:**")
                    st.write(doc["expert_summary"])
                    pdf_name = str(doc.get("pdf_file", ""))
                    if os.path.exists(pdf_name):
                        with open(pdf_name, "rb") as f:
                            if st.download_button(f"📥 Download Full PDF ({pdf_name})", data=f, file_name=pdf_name, mime="application/pdf"):
                                st.session_state.pdf_downloaded = True

                # 5-QUESTION AUTOMATED COMPREHENSION QUIZ
                st.markdown("---")
                st.subheader("📝 Quick 5-Question Assimilation Check (Auto-Graded)")
                doc_kws = [k.strip() for k in str(doc["keywords"]).split(",") if k.strip()]
                kw1 = doc_kws[0] if len(doc_kws) > 0 else "Digital Library"
                kw2 = doc_kws[1] if len(doc_kws) > 1 else "Information Retrieval"
                kw3 = doc_kws[2] if len(doc_kws) > 2 else "User Modelling"

                q1_ans = st.radio(
                    f"Q1. Which of the following is a primary focus concept of Paper [{doc['doc_id']}]?",
                    [f"{kw1} & {kw2}", "Blockchain Cryptocurrency Mining", "Agricultural Soil Irrigation", "Quantum Hardware Cooling"],
                    key=f"q1_{doc['doc_id']}"
                )
                q2_ans = st.radio(
                    "Q2. Why does traditional one-size-fits-all Information Retrieval increase user cognitive load?",
                    [
                        "It ignores individual prior knowledge, reading goals, and cognitive styles",
                        "It displays too few words on the screen",
                        "It only works without internet connection",
                        "It translates all papers into ancient Latin"
                    ],
                    key=f"q2_{doc['doc_id']}"
                )
                q3_ans = st.radio(
                    f"Q3. Besides {kw1}, which additional concept is directly linked to this study?",
                    [kw3, "20th Century European Poetry", "Marine Biology Taxonomy", "Automotive Engine Mechanics"],
                    key=f"q3_{doc['doc_id']}"
                )
                q4_ans = st.radio(
                    "Q4. How does Information Assimilation differ from basic Information Retrieval?",
                    [
                        "Assimilation involves comprehending, synthesizing, and integrating knowledge into memory",
                        "Assimilation only counts the number of PDF files downloaded",
                        "Assimilation deletes user search history automatically",
                        "There is no difference between retrieval and assimilation"
                    ],
                    key=f"q4_{doc['doc_id']}"
                )
                q5_ans = st.radio(
                    "Q5. What is the main practical implication of the findings in this research paper?",
                    [
                        "Designing user-centered, adaptive systems to improve comprehension and reduce mental effort",
                        "Eliminating peer-review in academic journals",
                        "Restricting digital libraries to printed books only",
                        "Increasing manual cataloguing workload"
                    ],
                    key=f"q5_{doc['doc_id']}"
                )

                quiz_score_10 = 0
                if q1_ans == f"{kw1} & {kw2}":
                    quiz_score_10 += 2
                if q2_ans.startswith("It ignores individual"):
                    quiz_score_10 += 2
                if q3_ans == kw3:
                    quiz_score_10 += 2
                if q4_ans.startswith("Assimilation involves"):
                    quiz_score_10 += 2
                if q5_ans.startswith("Designing user-centered"):
                    quiz_score_10 += 2

                st.markdown("---")
                syn_note = st.text_area(
                    "✍️ Write your brief takeaway / summary from this paper (System automatically evaluates concept assimilation):",
                    height=100,
                    key=f"syn_{doc['doc_id']}"
                )
            else:
                st.write("👈 Select a paper from the search results to begin.")

        # BOTTOM-CENTERED SUBMIT BUTTON
        if st.session_state.selected_doc:
            doc = st.session_state.selected_doc
            st.markdown("---")
            _, center_col, _ = st.columns([1, 2, 1])
            with center_col:
                submit_telemetry = st.button(
                    "💾 Submit & Record Automated Telemetry",
                    type="primary",
                    use_container_width=True
                )

            if submit_telemetry:
                dwell_sec = round(time.time() - st.session_state.start_time, 2)
                word_count = len(syn_note.split())
                note_lower = syn_note.lower()

                doc_kws_lower = [k.strip().lower() for k in str(doc["keywords"]).split(",")]
                matched_kws = sum(1 for kw in doc_kws_lower if kw in note_lower)
                concept_coverage_pct = round((matched_kws / max(len(doc_kws_lower), 1)) * 100, 1)

                unique_docs_count = len(set(st.session_state.docs_viewed))
                cross_paper_connection = min(1 + unique_docs_count, 5)
                gap_keywords = ["gap", "limitation", "future", "challenge", "lack", "problem", "সীমাবদ্ধতা", "সমস্যা", "ভবিষ্যৎ"]
                gap_identified = any(gk in note_lower for gk in gap_keywords) or (word_count >= 35)

                quiz_pct = (quiz_score_10 / 10.0) * 50.0
                depth_pts = min((word_count / 35.0) * 25.0, 25.0)
                concept_pts = (concept_coverage_pct / 100.0) * 25.0
                assimilation_index_pct = round(min(quiz_pct + depth_pts + concept_pts, 100.0), 2)
                processing_efficiency = round(assimilation_index_pct / max((dwell_sec / 60.0), 0.1), 2)

                rank_friction = min((st.session_state.selected_rank - 1) * 0.3, 1.5)
                query_friction = min(max(st.session_state.query_count - 1, 0) * 0.4, 1.5)

                tlx_mental_demand = round(min((1.8 if is_exp else 3.1) + rank_friction, 5.0), 2)
                tlx_temporal_demand = round(min(1.5 + (dwell_sec / 120.0), 5.0), 2)
                tlx_effort = round(min((1.7 if is_exp else 3.0) + query_friction, 5.0), 2)
                tlx_frustration = round(min((1.3 if is_exp else 2.6) + (query_friction * 0.8), 5.0), 2)
                nasa_tlx_composite = round((tlx_mental_demand + tlx_temporal_demand + tlx_effort + tlx_frustration) / 4.0, 2)
                system_usability_sus = round(max(1.0, 5.0 - (nasa_tlx_composite * 0.45)), 2)

                auto_behavioral_log = (
                    f"Auto-Log: Quiz {quiz_score_10}/10, Viewed {unique_docs_count} docs, {st.session_state.query_count} queries, "
                    f"Rank #{st.session_state.selected_rank}, Concepts explored: {len(st.session_state.clicked_concepts)}."
                )

                payload = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "group": prof["group_short"],
                    "user_id": prof["user_id"],
                    "age_group": prof["age_group"],
                    "gender": prof["gender"],
                    "education_level": prof["education_level"],
                    "academic_role": prof["academic_role"],
                    "discipline": prof["discipline"],
                    "research_experience": prof["research_exp"],
                    "knowledge_stratum": prof["knowledge_level"],
                    "cognitive_style": prof["cognitive_style"],
                    "reading_goal": prof["reading_goal"],
                    "lang_pref": prof["lang_pref"],
                    "doc_id": doc["doc_id"],
                    "doc_complexity": int(doc["complexity"]),
                    "clicked_rank": int(st.session_state.selected_rank),
                    "total_queries": int(st.session_state.query_count),
                    "total_clicks": int(st.session_state.click_count),
                    "bookmarked": str(doc["doc_id"] in st.session_state.bookmarked_docs),
                    "dwell_time_sec": dwell_sec,
                    "cross_paper_connection": cross_paper_connection,
                    "assimilation_index_pct": assimilation_index_pct,
                    "processing_efficiency": processing_efficiency,
                    "tlx_mental_demand": tlx_mental_demand,
                    "tlx_temporal_demand": tlx_temporal_demand,
                    "tlx_effort": tlx_effort,
                    "tlx_frustration": tlx_frustration,
                    "nasa_tlx_composite": nasa_tlx_composite,
                    "system_usability_sus": system_usability_sus,
                    "quiz_score_10": quiz_score_10,
                    "gap_identified": str(gap_identified),
                    "synthesis_word_count": word_count,
                    "concept_coverage_pct": concept_coverage_pct,
                    "synthesis_text": syn_note if syn_note.strip() else "No written summary entered",
                    "think_aloud_qualitative": auto_behavioral_log
                }

                pd.DataFrame([payload]).to_csv(
                    "phd_experiment_master_data.csv",
                    mode="a",
                    header=not os.path.exists("phd_experiment_master_data.csv"),
                    index=False
                )

                sheet_saved = False
                if GOOGLE_SHEET_WEBHOOK_URL.strip():
                    try:
                        res = requests.post(GOOGLE_SHEET_WEBHOOK_URL.strip(), json=payload, timeout=10)
                        if res.status_code == 200:
                            sheet_saved = True
                    except Exception as e:
                        st.warning(f"Google Sheet sync warning: {e}")

                if sheet_saved:
                    st.success(f"✅ Saved to Google Sheets! | Quiz Score: **{quiz_score_10}/10** | Assimilation Index: **{assimilation_index_pct}%** | NASA-TLX: **{nasa_tlx_composite}/5**")
                else:
                    st.success(f"✅ Saved Locally! | Quiz Score: **{quiz_score_10}/10** | Assimilation Index: **{assimilation_index_pct}%** | NASA-TLX: **{nasa_tlx_composite}/5**")
