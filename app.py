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
# CUSTOM CSS: COLORFUL BUTTONS & FIXED BOTTOM FOOTER BAR
# ==========================================================
st.markdown("""
<style>
    /* Primary & Form Submit Buttons (Vibrant Indigo-Blue Gradient) */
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
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.35);
    }

    /* Download Buttons (Teal Accent) */
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%);
        color: #FFFFFF !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    div.stDownloadButton > button:hover {
        background: linear-gradient(135deg, #0F766E 0%, #115E59 100%);
    }

    /* Fixed Bottom Footer Bar */
    .fixed-footer-bar {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background: #F8FAFC;
        border-top: 2px solid #CBD5E1;
        padding: 10px 24px;
        z-index: 999;
        box-shadow: 0 -4px 12px rgba(0, 0, 0, 0.08);
    }
    /* Add bottom padding to main block so content is not hidden behind footer */
    .block-container {
        padding-bottom: 95px !important;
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
    "start_time": time.time(),
    "selected_doc": None,
    "selected_rank": 0,
    "admin_unlocked": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# SIDEBAR: TELEMETRY & ADMIN EXPORT
st.sidebar.title("🛡️ Researcher & Telemetry Panel")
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

            with open("phd_experiment_master_data.csv", "rb") as raw_f:
                st.download_button(
                    label="📄 Download Raw CSV File",
                    data=raw_f,
                    file_name="phd_experiment_master_data_raw.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            if st.button("🗑️ Reset / Clear Old Test CSV", use_container_width=True):
                os.remove("phd_experiment_master_data.csv")
                st.success("Old test CSV cleared!")
                st.rerun()
        else:
            st.info("Local cache empty (Data is saved in Google Sheets).")

st.title("📚 SmartLib: Assimilation-Optimized Digital Library")
st.caption("Integrating User Modelling and Personalization to Optimize Information Assimilation in IR Systems")

# STEP 1: MANDATORY COMPREHENSIVE USER MODELLING
if not st.session_state.profile_completed:
    st.info("👋 **Step 1 of 2 (User Modelling & Pre-Test):** Please fill in your profile parameters to unlock the research papers.")

    with st.form("comprehensive_user_profile"):
        st.subheader("1️⃣ Experimental Setup & Demographic Profile")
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

        st.markdown("---")
        st.subheader("2️⃣ Cognitive, Digital Literacy & Task Context Profile")
        k1, k2, k3 = st.columns(3)
        with k1:
            knowledge_level = st.radio("Domain Prior Knowledge:", ["Novice (Level 1)", "Intermediate (Level 2)", "Expert (Level 3)"])
            pub_count = st.selectbox("Published Research Papers:", ["0 (None)", "1–3 Papers", "4–10 Papers", "10+ Papers"])
        with k2:
            cognitive_style = st.selectbox("Preferred Cognitive Style:", ["Visual (Concept Maps & Diagrams)", "Verbal/Textual (Structured Summaries)", "Analytical (Methods & Empirical Data)"])
            search_expertise = st.select_slider("Academic Search Expertise:", options=["Beginner", "Moderate", "Advanced", "Expert"], value="Moderate")
            ai_literacy = st.select_slider("AI Summarization Familiarity:", options=["Never Used", "Occasional", "Regular", "Power User"], value="Occasional")
        with k3:
            reading_goal = st.selectbox("Information Seeking Goal:", ["Quick Conceptual Overview", "Literature Review Synthesis", "Methodology Deep-Dive", "Research Gap Identification"])
            time_budget = st.select_slider("Available Reading Time:", options=["5 mins (Brief)", "15 mins (Moderate)", "30+ mins (Comprehensive)"], value="15 mins (Moderate)")
            lang_pref = st.selectbox("Preferred Summary Language:", ["Bilingual (Bengali + English)", "English Only"])

        st.markdown("---")
        st.subheader("3️⃣ Pre-Test Baseline Assessment")
        p1, p2 = st.columns(2)
        with p1:
            domain_familiarity = st.slider("Familiarity with Digital Library AI & Personalization (1=Low, 5=High):", 1, 5, 3)
        with p2:
            pre_test_concept = st.selectbox(
                "Baseline Check: Primary goal of User Modelling in IR?",
                ["Select an answer...", "To adapt retrieval ranking and presentation to individual user needs", "To increase server storage capacity", "To replace human librarians"]
            )

        if st.form_submit_button("✅ Save User Profile & Unlock Research Papers", use_container_width=True):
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
                    "pub_count": pub_count,
                    "knowledge_level": knowledge_level,
                    "user_lvl": level_map[knowledge_level],
                    "cognitive_style": cognitive_style,
                    "search_expertise": search_expertise,
                    "ai_literacy": ai_literacy,
                    "reading_goal": reading_goal,
                    "time_budget": time_budget,
                    "lang_pref": lang_pref,
                    "domain_familiarity": domain_familiarity,
                    "pre_test_score": 1 if "adapt retrieval ranking" in pre_test_concept else 0,
                }
                st.session_state.profile_completed = True
                st.session_state.start_time = time.time()
                st.rerun()

# STEP 2: PERSONALIZED DOCUMENTS & ASSIMILATION WORKSPACE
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
                st.rerun()

    # SEARCH BAR WITH SEARCH BUTTON
    with st.form("search_bar_form"):
        s_col1, s_col2, s_col3, s_col4 = st.columns([3.2, 0.9, 1.1, 1.1])
        with s_col1:
            query_input = st.text_input("🔍 Search Research Papers:", value=st.session_state.active_query, placeholder="e.g., personalization, cognitive load, adaptive summary...")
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
        if query_input.strip() and (not st.session_state.search_history or st.session_state.search_history[-1] != query_input.strip()):
            st.session_state.search_history.append(query_input.strip())
            st.session_state.query_count += 1

    query = st.session_state.active_query

    def rank_documents(dataframe, search_query, target_level, goal, personalized):
        temp_df = dataframe.copy()
        corpus = temp_df["title"].fillna("") + " " + temp_df["keywords"].fillna("") + " " + temp_df["expert_summary"].fillna("")
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus)

        if search_query.strip():
            temp_df["relevance_score"] = cosine_similarity(vectorizer.transform([search_query]), tfidf_matrix).flatten()
        else:
            temp_df["relevance_score"] = 0.5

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

    ranked_df = rank_documents(df, query, user_lvl, prof["reading_goal"], is_exp)
    if lvl_filter != "All Levels":
        f_num = 1 if "1" in lvl_filter else (2 if "2" in lvl_filter else 3)
        ranked_df = ranked_df[ranked_df["complexity"] == f_num].reset_index(drop=True)
    display_df = ranked_df.head(top_k)

    col1, col2 = st.columns([1.15, 1.85])
    with col1:
        st.subheader(f"📑 Ranked Repository ({len(display_df)} of {len(df)})")
        for idx, row in display_df.iterrows():
            with st.container(border=True):
                st.markdown(f"**#{idx+1} [{row['doc_id']}] {row['title']}**")
                if is_exp:
                    badge = "🟢 Level 1" if row["complexity"] == 1 else ("🟡 Level 2" if row["complexity"] == 2 else "🔴 Level 3")
                    st.caption(f"{badge} | Readability: {row['readability_score']} | Fit: {row['final_score']:.2f}")
                else:
                    st.caption(f"Relevance Score: {row['final_score']:.2f}")

                b1, b2 = st.columns(2)
                with b1:
                    if st.button("📖 Assimilate", key=f"open_{row['doc_id']}", use_container_width=True):
                        st.session_state.click_count += 1
                        st.session_state.docs_viewed.append(row["doc_id"])
                        st.session_state.start_time = time.time()
                        st.session_state.selected_doc = row.to_dict()
                        st.session_state.selected_rank = idx + 1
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
                    if "5 mins" in prof["time_budget"]:
                        b_sum, e_sum = b_sum[:240] + "...", e_sum[:320] + "..."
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
                            st.download_button(f"📥 Download Full PDF ({pdf_name})", data=f, file_name=pdf_name, mime="application/pdf")
                    else:
                        st.warning(f"PDF '{pdf_name}' not found.")
            else:
                st.write("**Standard Abstract / Text:**")
                st.write(doc["expert_summary"])
                pdf_name = str(doc.get("pdf_file", ""))
                if os.path.exists(pdf_name):
                    with open(pdf_name, "rb") as f:
                        st.download_button(f"📥 Download Full PDF ({pdf_name})", data=f, file_name=pdf_name, mime="application/pdf")

            st.markdown("---")
            st.markdown("#### 📊 Post-Reading Assimilation, NASA-TLX & Usability Survey")
            m1, m2, m3 = st.columns(3)
            with m1:
                post_knowledge = st.slider("Post-Reading Knowledge (1-5)", 1, 5, 4, key=f"pk_{doc['doc_id']}")
                concept_clarity = st.slider("Conceptual Clarity (1-5)", 1, 5, 4, key=f"cc_{doc['doc_id']}")
                cross_connection = st.slider("Cross-Paper Connection (1-5)", 1, 5, 3, key=f"xc_{doc['doc_id']}")
            with m2:
                tlx_mental = st.slider("NASA-TLX: Mental Demand (1-5)", 1, 5, 2, key=f"md_{doc['doc_id']}")
                tlx_temporal = st.slider("NASA-TLX: Time Demand (1-5)", 1, 5, 2, key=f"td_{doc['doc_id']}")
                tlx_effort = st.slider("NASA-TLX: Effort Required (1-5)", 1, 5, 2, key=f"ef_{doc['doc_id']}")
            with m3:
                tlx_frustration = st.slider("NASA-TLX: Frustration (1-5)", 1, 5, 1, key=f"fr_{doc['doc_id']}")
                sys_usability = st.slider("System Usability / SUS (1-5)", 1, 5, 4, key=f"sus_{doc['doc_id']}")
                quiz_score = st.number_input("Comprehension Quiz Score (0-10)", 0, 10, 8, key=f"qz_{doc['doc_id']}")

            gap_found = st.checkbox("✅ I identified a clear Research Gap from this paper", key=f"gap_{doc['doc_id']}")
            syn_note = st.text_area("✍️ Synthesis Summary & Takeaways:", height=85, key=f"syn_{doc['doc_id']}")
            ta_note = st.text_area("🗣️ Think-Aloud / Qualitative Reflection:", height=60, key=f"ta_{doc['doc_id']}")

            # ==========================================================
            # FIXED BOTTOM FOOTER BAR WITH COLORFUL SUBMIT BUTTON
            # ==========================================================
            st.markdown("""
            <style>
                div[data-testid="stVerticalBlockBorderWrapper"]:has(span#footer-anchor) {
                    position: fixed;
                    bottom: 0;
                    left: 0;
                    width: 100%;
                    background: linear-gradient(90deg, #F1F5F9 0%, #E2E8F0 100%);
                    border-top: 2px solid #94A3B8;
                    padding: 10px 28px;
                    z-index: 9999;
                    box-shadow: 0 -4px 14px rgba(0, 0, 0, 0.12);
                }
                div[data-testid="stVerticalBlockBorderWrapper"]:has(span#footer-anchor) div.stButton > button {
                    background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
                    font-size: 16px !important;
                    padding: 0.6rem 1.2rem !important;
                    box-shadow: 0 3px 10px rgba(5, 150, 105, 0.35) !important;
                }
                div[data-testid="stVerticalBlockBorderWrapper"]:has(span#footer-anchor) div.stButton > button:hover {
                    background: linear-gradient(135deg, #047857 0%, #065F46 100%) !important;
                }
            </style>
            """, unsafe_allow_html=True)

            with st.container():
                st.markdown('<span id="footer-anchor"></span>', unsafe_allow_html=True)
                f_col1, f_col2 = st.columns([2.5, 2])
                with f_col1:
                    st.markdown(f"📌 **Ready to Submit:** User `{prof['user_id']}` | Active Paper: **[{doc['doc_id']}]**")
                with f_col2:
                    submit_telemetry = st.button("💾 Submit & Record Complete Experiment Telemetry", use_container_width=True)

            if submit_telemetry:
                dwell_sec = round(time.time() - st.session_state.start_time, 2)
                nasa_tlx_composite = round((tlx_mental + tlx_temporal + tlx_effort + tlx_frustration) / 4.0, 2)
                assimilation_index = round(((post_knowledge + concept_clarity + cross_connection) / 15.0) * 100, 2)
                efficiency_score = round(assimilation_index / max((dwell_sec / 60.0), 0.1), 2)

                doc_kws = [k.strip().lower() for k in str(doc["keywords"]).split(",")]
                matched_kws = sum(1 for kw in doc_kws if kw in syn_note.lower())
                concept_coverage_pct = round((matched_kws / max(len(doc_kws), 1)) * 100, 1)

                payload = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "group": prof["group_short"], "user_id": prof["user_id"], "age_group": prof["age_group"],
                    "gender": prof["gender"], "education_level": prof["education_level"], "academic_role": prof["academic_role"],
                    "discipline": prof["discipline"], "research_experience": prof["research_exp"], "publications": prof["pub_count"],
                    "domain_familiarity": prof["domain_familiarity"], "knowledge_stratum": prof["knowledge_level"],
                    "cognitive_style": prof["cognitive_style"], "search_expertise": prof["search_expertise"],
                    "ai_literacy": prof["ai_literacy"], "reading_goal": prof["reading_goal"], "time_budget": prof["time_budget"],
                    "lang_pref": prof["lang_pref"], "pre_test_score": prof["pre_test_score"], "doc_id": doc["doc_id"],
                    "doc_complexity": int(doc["complexity"]), "clicked_rank": int(st.session_state.selected_rank),
                    "total_queries": int(st.session_state.query_count), "total_clicks": int(st.session_state.click_count),
                    "bookmarked": str(doc["doc_id"] in st.session_state.bookmarked_docs), "dwell_time_sec": dwell_sec,
                    "post_knowledge": post_knowledge, "concept_clarity": concept_clarity, "cross_paper_connection": cross_connection,
                    "assimilation_index_pct": assimilation_index, "processing_efficiency": efficiency_score,
                    "tlx_mental_demand": tlx_mental, "tlx_temporal_demand": tlx_temporal, "tlx_effort": tlx_effort,
                    "tlx_frustration": tlx_frustration, "nasa_tlx_composite": nasa_tlx_composite,
                    "system_usability_sus": sys_usability, "quiz_score_10": int(quiz_score), "gap_identified": str(gap_found),
                    "synthesis_word_count": len(syn_note.split()), "concept_coverage_pct": concept_coverage_pct,
                    "synthesis_text": syn_note, "think_aloud_qualitative": ta_note
                }

                # ১. লোকাল CSV ব্যাকআপ সেভ
                pd.DataFrame([payload]).to_csv(
                    "phd_experiment_master_data.csv",
                    mode="a",
                    header=not os.path.exists("phd_experiment_master_data.csv"),
                    index=False
                )

                # ২. সরাসরি Google Sheets-এ স্থায়ীভাবে সেভ করা
                sheet_saved = False
                if GOOGLE_SHEET_WEBHOOK_URL.strip():
                    try:
                        res = requests.post(GOOGLE_SHEET_WEBHOOK_URL.strip(), json=payload, timeout=10)
                        if res.status_code == 200:
                            sheet_saved = True
                    except Exception as e:
                        st.warning(f"Google Sheet sync warning: {e}")

                if sheet_saved:
                    st.toast(f"✅ Saved to Google Sheets! Assimilation: {assimilation_index}%")
                    st.success(f"✅ Permanently Saved to Google Sheets! | ID: `{prof['user_id']}` | Assimilation Index: **{assimilation_index}%** | NASA-TLX: **{nasa_tlx_composite}/5**")
                else:
                    st.toast(f"✅ Saved locally! Assimilation: {assimilation_index}%")
                    st.success(f"✅ Saved locally! (Paste your Google Script URL on line 16 for cloud sync) | Assimilation: **{assimilation_index}%**")
        else:
            st.write("👈 Select a paper from the left repository to begin.")
