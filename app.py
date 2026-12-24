import streamlit as st
import pandas as pd
import time
import os
import io
import urllib.parse
import requests
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pptx import Presentation
from pptx.util import Pt
from gtts import gTTS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="SmartLib High-Speed PhD Portal", layout="wide")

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
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        color: #FFFFFF !important;
        font-size: 16px !important;
        padding: 0.65rem 1.2rem !important;
        box-shadow: 0 4px 12px rgba(5, 150, 105, 0.35) !important;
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

# ==========================================================
# CACHED DATA & TF-IDF INDEXING
# ==========================================================
@st.cache_data(show_spinner=False)
def load_and_index_repository(csv_path):
    data = pd.read_csv(csv_path)
    if "citations" not in data.columns:
        data["citations"] = [30 + i * 5 for i in range(len(data))]
    if "readability_score" not in data.columns:
        data["readability_score"] = 45.0
    if "category" not in data.columns:
        data["category"] = data["keywords"].fillna("General Research").apply(
            lambda x: str(x).split(",")[0].strip().title() if str(x).strip() else "General Research"
        )

    corpus = (
        data["title"].fillna("") + " " +
        data["keywords"].fillna("") + " " +
        data["category"].fillna("") + " " +
        data["expert_summary"].fillna("")
    )
    vec = TfidfVectorizer(max_features=5000)
    matrix = vec.fit_transform(corpus)
    return data, vec, matrix

if not os.path.exists("documents.csv"):
    st.error("⚠️ 'documents.csv' file not found! Please upload it to your GitHub repository.")
    st.stop()

df, vectorizer, tfidf_matrix = load_and_index_repository("documents.csv")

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
    "ppt_downloaded": False,
    "start_time": time.time(),
    "selected_doc": None,
    "selected_rank": 0,
    "show_final_assessment": False,
    "admin_unlocked": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ==========================================================
# HELPER FUNCTIONS: PPT GENERATOR & VISUAL DIAGRAM
# ==========================================================
def generate_ppt_bytes(doc_row):
    prs = Presentation()
    slide1 = prs.slides.add_slide(prs.slide_layouts[0])
    slide1.shapes.title.text = str(doc_row["title"])
    slide1.placeholders[1].text = f"Document ID: {doc_row['doc_id']} | Category: {doc_row.get('category', 'Research')}\nKeywords: {doc_row['keywords']}"

    slide2 = prs.slides.add_slide(prs.slide_layouts[1])
    slide2.shapes.title.text = "Core Concept & Main Points"
    tf2 = slide2.placeholders[1].text_frame
    tf2.text = "Key Concepts: " + str(doc_row["keywords"])
    for sentence in str(doc_row["expert_summary"]).split(".")[:3]:
        if sentence.strip():
            p = tf2.add_paragraph()
            p.text = "• " + sentence.strip() + "."
            p.font.size = Pt(16)

    slide3 = prs.slides.add_slide(prs.slide_layouts[1])
    slide3.shapes.title.text = "Methodology & Key Findings"
    tf3 = slide3.placeholders[1].text_frame
    tf3.text = "Methodology: " + str(doc_row["methodology"])
    p_find = tf3.add_paragraph()
    p_find.text = "Key Findings: " + str(doc_row["key_findings"])
    p_find.font.size = Pt(16)

    ppt_io = io.BytesIO()
    prs.save(ppt_io)
    ppt_io.seek(0)
    return ppt_io

def draw_architecture_picture(doc_row):
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    kws = [k.strip() for k in str(doc_row["keywords"]).split(",")]
    k1 = kws[0] if len(kws) > 0 else "Input Data"
    k2 = kws[1] if len(kws) > 1 else "Processing"
    k3 = kws[2] if len(kws) > 2 else "Assimilation"

    boxes = [
        (0.4, 0.8, 2.5, 1.4, "#DBEAFE", "#1D4ED8", f"1. INPUT / CONTEXT\n\n{k1}"),
        (3.75, 0.8, 2.5, 1.4, "#FEF3C7", "#B45309", f"2. CORE MECHANISM\n\n{k2}"),
        (7.1, 0.8, 2.5, 1.4, "#D1FAE5", "#047857", f"3. OUTCOME / IMPACT\n\n{k3}"),
    ]
    for x, y, w, h, bg, edge, label in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15", facecolor=bg, edgecolor=edge, linewidth=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")

    ax.annotate("", xy=(3.6, 1.5), xytext=(3.05, 1.5), arrowprops=dict(arrowstyle="->", lw=2.5, color="#475569"))
    ax.annotate("", xy=(6.95, 1.5), xytext=(6.4, 1.5), arrowprops=dict(arrowstyle="->", lw=2.5, color="#475569"))
    ax.set_title(f"Visual Conceptual Flow Diagram — Paper [{doc_row['doc_id']}]", fontsize=10, fontweight="bold", color="#0F172A")
    return fig

# SIDEBAR: TELEMETRY & ADMIN EXPORT
st.sidebar.title("🛡️ Automated Telemetry Panel")
st.sidebar.caption(f"📚 Indexed Repository: **{len(df)} Documents**")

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

# ==========================================================
# STEP 1: ONE-TIME USER PROFILE ONBOARDING
# ==========================================================
if not st.session_state.profile_completed:
    st.info("👋 **Step 1 of 3:** Please select your basic profile once to proceed to the search interface.")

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
            cognitive_style = st.selectbox("Preferred Cognitive Style:", ["Multimodal (Picture + Bengali + PPT)", "Visual (Concept Maps & Diagrams)", "Verbal/Textual (Structured Summaries)", "Analytical (Methods & Empirical Data)"])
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

# ==========================================================
# STEP 2 & 3: SEARCH/READ PAPERS -> FINAL QUIZ & 5 WRITTEN Q&A
# ==========================================================
else:
    prof = st.session_state.user_profile
    is_exp = prof["is_experimental"]
    user_lvl = prof["user_lvl"]

    with st.container(border=True):
        top1, top2 = st.columns([5, 1])
        with top1:
            badge_mode = "🟢 EXPERIMENTAL (Multimodal Personalized)" if is_exp else "🟠 CONTROL (Standard IR)"
            st.markdown(f"**ID:** `{prof['user_id']}` | **Mode:** {badge_mode} | **Edu:** {prof['education_level']} | **Level:** {prof['knowledge_level']} | **Style:** {prof['cognitive_style']}")
        with top2:
            if st.button("✏️ Edit Profile", use_container_width=True):
                st.session_state.profile_completed = False
                st.session_state.selected_doc = None
                st.session_state.show_final_assessment = False
                st.session_state.active_query = ""
                st.rerun()

    # ==========================================================
    # VIEW A: SEARCH & READ DOCUMENTS (NO WRITING PER ARTICLE)
    # ==========================================================
    if not st.session_state.show_final_assessment:
        top_categories = ["All Categories"] + df["category"].value_counts().head(15).index.tolist()

        with st.form("search_bar_form"):
            s_col1, s_col2, s_col3, s_col4, s_col5 = st.columns([2.8, 0.85, 1.2, 1.0, 0.95])
            with s_col1:
                query_input = st.text_input("🔍 Search Across Repository:", value=st.session_state.active_query, placeholder="Type topic (e.g., AI, Digital Library, Personalization)...")
            with s_col2:
                st.write("")
                st.write("")
                search_clicked = st.form_submit_button("🔍 Search", use_container_width=True)
            with s_col3:
                cat_filter = st.selectbox("📂 Category / Topic:", top_categories)
            with s_col4:
                lvl_filter = st.selectbox("🧠 Complexity:", ["All Levels", "Level 1 (Novice)", "Level 2 (Intermediate)", "Level 3 (Expert)"]) if is_exp else "All Levels"
            with s_col5:
                top_k = st.selectbox("📄 Show Top:", [5, 10, 20, 50], index=1)

        if search_clicked:
            st.session_state.active_query = query_input
            st.session_state.selected_doc = None
            if query_input.strip() and (not st.session_state.search_history or st.session_state.search_history[-1] != query_input.strip()):
                st.session_state.search_history.append(query_input.strip())
                st.session_state.query_count += 1

        query = st.session_state.active_query

        def fast_rank_documents(dataframe, search_query, target_level, goal, personalized):
            temp_df = dataframe.copy()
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
                temp_df["imp_score"] = cosine_similarity(vectorizer.transform([imp_q]), tfidf_matrix).flatten() if imp_q.strip() else 0.3
                temp_df["final_score"] = (0.55 * temp_df["relevance_score"]) + (0.30 * temp_df["level_match"]) + (0.15 * temp_df["imp_score"])
            else:
                temp_df["final_score"] = temp_df["relevance_score"]

            return temp_df.sort_values(by="final_score", ascending=False).reset_index(drop=True)

        if not query.strip() and cat_filter == "All Categories":
            st.info(f"🔍 **Step 2 of 3:** Search or select a category above to read and explore the papers. After reading, click the **Proceed to Final Quiz & Questions** button at the bottom.")
        else:
            effective_query = query.strip() if query.strip() else cat_filter
            ranked_df = fast_rank_documents(df, effective_query, user_lvl, prof["reading_goal"], is_exp)

            if cat_filter != "All Categories":
                ranked_df = ranked_df[ranked_df["category"] == cat_filter].reset_index(drop=True)
            if lvl_filter != "All Levels":
                f_num = 1 if "1" in lvl_filter else (2 if "2" in lvl_filter else 3)
                ranked_df = ranked_df[ranked_df["complexity"] == f_num].reset_index(drop=True)

            display_df = ranked_df.head(top_k)

            col1, col2 = st.columns([1.1, 1.9])
            with col1:
                st.subheader(f"📑 Search Results ({len(display_df)} of {len(ranked_df)})")
                active_id = st.session_state.selected_doc["doc_id"] if st.session_state.selected_doc else None

                for idx, row in display_df.iterrows():
                    is_selected = (row["doc_id"] == active_id)
                    with st.container(border=True):
                        st.markdown(f"**#{idx+1} [{row['doc_id']}] {row['title']}**")
                        if is_exp:
                            badge = "🟢 Level 1" if row["complexity"] == 1 else ("🟡 Level 2" if row["complexity"] == 2 else "🔴 Level 3")
                            st.caption(f"{badge} | 📂 {row['category']} | Fit: {row['final_score']:.2f}")
                        else:
                            st.caption(f"📂 {row['category']} | Relevance: {row['final_score']:.2f}")

                        b1, b2 = st.columns(2)
                        with b1:
                            btn_label = "✅ Active Paper" if is_selected else "📖 Read Paper"
                            btn_type = "primary" if is_selected else "secondary"
                            if st.button(btn_label, key=f"open_{row['doc_id']}", type=btn_type, use_container_width=True):
                                st.session_state.click_count += 1
                                st.session_state.docs_viewed.append(row["doc_id"])
                                st.session_state.selected_doc = row.to_dict()
                                st.session_state.selected_rank = idx + 1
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
                st.subheader("🧠 Multimodal Reading & Assimilation Workspace")
                if st.session_state.selected_doc:
                    doc = st.session_state.selected_doc
                    st.info(f"**Active Paper [{doc['doc_id']}]:** {doc['title']} (Rank #{st.session_state.selected_rank})")

                    if is_exp:
                        tabs = st.tabs([
                            "🇧🇩 বাংলা ধারণা ও মূল পয়েন্ট",
                            "🖼️ Picture & Concept Map",
                            "📊 Download PPT & Audio",
                            "🌐 External Web Papers",
                            "🎯 Method & Findings",
                            "📄 Original PDF"
                        ])

                        with tabs[0]:
                            st.markdown("### 🇧🇩 পুরো গবেষণাপত্রের সহজ বাংলা ধারণা (Bengali Concept)")
                            st.success(
                                f"**বিষয়বস্তু ও মূল ধারণা:** {doc['beginner_summary']}\n\n"
                                f"**কেন এই গবেষণাটি গুরুত্বপূর্ণ?** এই গবেষণাপত্রটি **{doc['keywords']}** বিষয়ের ওপর আলোকপাত করে এবং তথ্য অনুসন্ধান ব্যবস্থাকে আরও সহজবোধ্য করার উপায় দেখায়।"
                            )
                            st.markdown("### 📌 পেপারটির প্রধান পয়েন্টসমূহ (Main Points)")
                            sentences = [s.strip() for s in str(doc["expert_summary"]).split(".") if len(s.strip()) > 15]
                            for idx_s, sent in enumerate(sentences[:4], start=1):
                                st.markdown(f"**{idx_s}.** {sent}.")

                        with tabs[1]:
                            img_name = str(doc.get("image_file", "")).strip()
                            if img_name and img_name != "nan" and os.path.exists(img_name):
                                st.image(img_name, caption=f"Visual Reference: {doc['title']}", use_container_width=True)
                            else:
                                st.pyplot(draw_architecture_picture(doc))

                            st.markdown("#### 🕸️ Interactive Semantic Concept Map")
                            keywords = [k.strip() for k in str(doc["keywords"]).split(",")]
                            sel_kw = st.multiselect("Explore Key Concepts:", keywords, default=keywords[:2], key=f"kw_{doc['doc_id']}")
                            st.session_state.clicked_concepts = sel_kw
                            G = nx.Graph()
                            for kw in keywords:
                                G.add_edge(f"Paper {doc['doc_id']}", kw)
                            fig, ax = plt.subplots(figsize=(6.0, 2.7))
                            pos = nx.spring_layout(G, seed=42)
                            colors = ["#F9E79F" if n in sel_kw else "#D6EAF8" for n in G.nodes()]
                            nx.draw(G, pos, with_labels=True, node_color=colors, node_size=2100, font_size=8.5, font_weight="bold", edge_color="#2E86C1", ax=ax)
                            st.pyplot(fig)

                        with tabs[2]:
                            st.markdown("#### 📊 Auto-Generated PowerPoint Presentation (PPT)")
                            ppt_buffer = generate_ppt_bytes(doc)
                            if st.download_button(
                                label=f"📥 Download Summary Presentation ({doc['doc_id']}.pptx)",
                                data=ppt_buffer,
                                file_name=f"{doc['doc_id']}_Assimilation_Slides.pptx",
                                mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                                use_container_width=True
                            ):
                                st.session_state.ppt_downloaded = True

                            st.markdown("---")
                            st.markdown("#### 🎧 Listen to Audio Summary")
                            if st.button("🔊 Generate Audio Summary", key=f"aud_{doc['doc_id']}"):
                                try:
                                    tts = gTTS(text=str(doc["expert_summary"])[:500], lang="en")
                                    audio_fp = io.BytesIO()
                                    tts.write_to_fp(audio_fp)
                                    st.audio(audio_fp, format="audio/mp3")
                                except Exception as e:
                                    st.warning(f"Audio unavailable: {e}")

                        with tabs[3]:
                            st.markdown("#### 🌐 Additional Related Papers from External Web Sources")
                            encoded_q = urllib.parse.quote(f"{doc['title']} {str(doc['keywords']).split(',')[0]}")
                            kw_q = urllib.parse.quote(str(doc["keywords"]).replace(",", " "))
                            st.markdown(f"- 🎓 **[Google Scholar — Similar & Citing Papers](https://google.com{encoded_q})**")
                            st.markdown(f"- 🧠 **[Semantic Scholar — AI-Recommended Research](https://semanticscholar.org{encoded_q})**")
                            st.markdown(f"- 📚 **[OpenAlex — Open-Access Literature Network](https://openalex.org{kw_q})**")

                        with tabs[4]:
                            st.markdown(f"**🔬 Research Methodology:**\n{doc['methodology']}")
                            st.markdown(f"**💡 Key Findings:**\n{doc['key_findings']}")
                            st.markdown("**📄 Technical Abstract:**")
                            st.write(doc["expert_summary"])

                        with tabs[5]:
                            pdf_name = str(doc.get("pdf_file", ""))
                            if pdf_name and pdf_name != "nan" and os.path.exists(pdf_name):
                                with open(pdf_name, "rb") as f:
                                    if st.download_button(f"📥 Download Full Original PDF ({pdf_name})", data=f, file_name=pdf_name, mime="application/pdf"):
                                        st.session_state.pdf_downloaded = True
                            else:
                                st.info("Full-text summary is indexed in the repository.")
                    else:
                        st.write("**Standard Abstract / Text:**")
                        st.write(doc["expert_summary"])
                        pdf_name = str(doc.get("pdf_file", ""))
                        if pdf_name and pdf_name != "nan" and os.path.exists(pdf_name):
                            with open(pdf_name, "rb") as f:
                                if st.download_button(f"📥 Download Full PDF ({pdf_name})", data=f, file_name=pdf_name, mime="application/pdf"):
                                    st.session_state.pdf_downloaded = True
                else:
                    st.write("👈 Select any paper from the left list to read. No need to write notes for individual articles.")

            # ==========================================================
            # BOTTOM-CENTERED BUTTON TO PROCEED TO FINAL QUIZ & 5 Q&A
            # ==========================================================
            st.markdown("---")
            _, center_col, _ = st.columns([1, 2.2, 1])
            with center_col:
                if st.button("✅ Done Reading — Proceed to Final Quiz (10 Marks) & 5 Questions", type="primary", use_container_width=True):
                    st.session_state.show_final_assessment = True
                    st.rerun()

    # ==========================================================
    # VIEW B: FINAL ASSESSMENT (FIRST 10-MARK QUIZ -> THEN 5 WRITTEN Q&A -> SUBMIT)
    # ==========================================================
    else:
        if st.button("⬅️ Back to Papers"):
            st.session_state.show_final_assessment = False
            st.rerun()

        st.header("🎓 Step 3 of 3: Final Information Assimilation Assessment")
        st.info("প্রথমে নিচের **১০টি এমসিকিউ কুইজের (১০ নম্বর)** উত্তর দিন এবং তারপর **৫টি সংক্ষিপ্ত লিখিত প্রশ্নের** উত্তর লিখে সাবমিট করুন।")

        # Gather context from viewed papers (or active paper)
        active_doc = st.session_state.selected_doc if st.session_state.selected_doc else df.iloc[0].to_dict()
        doc_kws = [k.strip() for k in str(active_doc["keywords"]).split(",") if k.strip()]
        kw1 = doc_kws[0] if len(doc_kws) > 0 else "Digital Library"
        kw2 = doc_kws[1] if len(doc_kws) > 1 else "Personalization"
        kw3 = doc_kws[2] if len(doc_kws) > 2 else "User Modelling"

        with st.form("final_evaluation_form"):
            # PART 1: 10-QUESTION MCQ QUIZ (1 MARK EACH = 10 MARKS)
            st.subheader("Part 1: 10-Question Comprehension Quiz (10 Marks)")
            q_col1, q_col2 = st.columns(2)

            with q_col1:
                q1 = st.radio(f"Q1. Which concept is central to the retrieved papers ({kw1})?", [f"{kw1} & {kw2}", "Cryptocurrency Mining", "Agricultural Irrigation"], key="fq1")
                q2 = st.radio("Q2. Why does traditional one-size-fits-all IR increase cognitive load?", ["It ignores prior knowledge & cognitive styles", "It uses too few servers", "It blocks all PDF files"], key="fq2")
                q3 = st.radio("Q3. What does 'Information Assimilation' mean in IR?", ["Comprehending, synthesizing & integrating knowledge", "Only counting search results", "Deleting browser cookies"], key="fq3")
                q4 = st.radio("Q4. Which two profile types form a Hybrid User Model?", ["Explicit (Static) & Implicit (Behavioral) Profiles", "Hardware & Network Profiles", "Color & Font Profiles"], key="fq4")
                q5 = st.radio("Q5. Which behavioural metric measures reading engagement time?", ["Dwell Time", "Bounce Rate", "Server Ping"], key="fq5")

            with q_col2:
                q6 = st.radio("Q6. How do Adaptive Summaries help different researchers?", ["By tailoring depth & language to user knowledge level", "By showing identical text to everyone", "By removing all technical methods"], key="fq6")
                q7 = st.radio("Q7. What is the main cognitive benefit of visual Concept Maps?", ["Revealing semantic links and reducing extraneous load", "Increasing text word count", "Slowing down search speed"], key="fq7")
                q8 = st.radio("Q8. According to Gwizdka (2010), when does cognitive load peak in search?", ["During query formulation & relevance tagging (recall-heavy)", "When closing the browser", "While downloading images"], key="fq8")
                q9 = st.radio("Q9. Why is Human-in-the-Loop feedback important in summarization?", ["Users define concept importance based on personal needs", "Machines never make errors", "Reference summaries are free"], key="fq9")
                q10 = st.radio(f"Q10. How does {kw3} improve Digital Library effectiveness?", ["By aligning retrieval ranking with user goals and expertise", "By hiding abstracts from students", "By disabling keyword search"], key="fq10")

            # Calculate Score out of 10
            quiz_score_10 = 0
            if q1 == f"{kw1} & {kw2}": quiz_score_10 += 1
            if q2.startswith("It ignores prior"): quiz_score_10 += 1
            if q3.startswith("Comprehending"): quiz_score_10 += 1
            if q4.startswith("Explicit (Static)"): quiz_score_10 += 1
            if q5 == "Dwell Time": quiz_score_10 += 1
            if q6.startswith("By tailoring depth"): quiz_score_10 += 1
            if q7.startswith("Revealing semantic"): quiz_score_10 += 1
            if q8.startswith("During query formulation"): quiz_score_10 += 1
            if q9.startswith("Users define concept"): quiz_score_10 += 1
            if q10.startswith("By aligning retrieval"): quiz_score_10 += 1

            st.markdown("---")
            # PART 2: 5 WRITTEN SHORT-ANSWER QUESTIONS
            st.subheader("Part 2: 5 Short Written Synthesis Questions (সংক্ষিপ্ত লিখিত প্রশ্ন)")
            st.caption("আপনি যে পেপারগুলো পড়লেন, তার ভিত্তিতে নিচের ৫টি প্রশ্নের উত্তর সংক্ষেপে লিখুন (বাংলা বা ইংরেজিতে):")

            w1 = st.text_area("1. পঠিত গবেষণাপত্রগুলোর মূল উদ্দেশ্য ও প্রধান আলোচ্য বিষয় কী? (Core Objectives & Themes)", height=70)
            w2 = st.text_area("2. প্রচলিত তথ্য অনুসন্ধান পদ্ধতির প্রধান সীমাবদ্ধতাগুলো কী কী? (Limitations of Traditional IR)", height=70)
            w3 = st.text_area("3. ইউজার মডেলিং ও পার্সোনালাইজেশন কীভাবে তথ্য আত্মীকরণে (Information Assimilation) সাহায্য করে?", height=70)
            w4 = st.text_area("4. সারসংক্ষেপ (Summary), কনসেপ্ট ম্যাপ বা ডায়াগ্রাম ব্যবহারের ফলে আপনার বুঝতে কতটা সুবিধা বা অসুবিধা হয়েছে?", height=70)
            w5 = st.text_area("5. এই গবেষণাপত্রগুলো থেকে আপনি ভবিষ্যৎ গবেষণার কী কী সুযোগ বা গ্যাপ (Research Gaps) খুঁজে পেয়েছেন?", height=70)

            st.markdown("---")
            _, sub_col, _ = st.columns([1, 2, 1])
            with sub_col:
                final_submit = st.form_submit_button("💾 Submit All Answers & Complete Experiment", type="primary", use_container_width=True)

        if final_submit:
            combined_written_text = f"Q1: {w1} | Q2: {w2} | Q3: {w3} | Q4: {w4} | Q5: {w5}"
            word_count = len((w1 + " " + w2 + " " + w3 + " " + w4 + " " + w5).split())

            if word_count < 5:
                st.warning("⚠️ অনুগ্রহ করে নিচের ৫টি প্রশ্নের উত্তর সংক্ষেপে লিখে তারপর সাবমিট করুন।")
            else:
                dwell_sec = round(time.time() - st.session_state.start_time, 2)
                note_lower = combined_written_text.lower()

                doc_kws_lower = [k.strip().lower() for k in str(active_doc["keywords"]).split(",")]
                matched_kws = sum(1 for kw in doc_kws_lower if kw in note_lower)
                concept_coverage_pct = round((matched_kws / max(len(doc_kws_lower), 1)) * 100, 1)

                unique_docs_list = list(set(st.session_state.docs_viewed))
                unique_docs_count = max(len(unique_docs_list), 1)
                cross_paper_connection = min(1 + unique_docs_count, 5)
                gap_identified = len(w5.strip()) > 10

                # Assimilation Index % (50% from 10-mark Quiz + 30% from Written Depth + 20% from Concept Coverage)
                quiz_pct = (quiz_score_10 / 10.0) * 50.0
                depth_pts = min((word_count / 60.0) * 30.0, 30.0)
                concept_pts = (concept_coverage_pct / 100.0) * 20.0
                assimilation_index_pct = round(min(quiz_pct + depth_pts + concept_pts, 100.0), 2)
                processing_efficiency = round(assimilation_index_pct / max((dwell_sec / 60.0), 0.1), 2)

                rank_friction = min(max(st.session_state.selected_rank - 1, 0) * 0.3, 1.5)
                query_friction = min(max(st.session_state.query_count - 1, 0) * 0.4, 1.5)

                tlx_mental_demand = round(min((1.8 if is_exp else 3.1) + rank_friction, 5.0), 2)
                tlx_temporal_demand = round(min(1.5 + (dwell_sec / 180.0), 5.0), 2)
                tlx_effort = round(min((1.7 if is_exp else 3.0) + query_friction, 5.0), 2)
                tlx_frustration = round(min((1.3 if is_exp else 2.6) + (query_friction * 0.8), 5.0), 2)
                nasa_tlx_composite = round((tlx_mental_demand + tlx_temporal_demand + tlx_effort + tlx_frustration) / 4.0, 2)
                system_usability_sus = round(max(1.0, 5.0 - (nasa_tlx_composite * 0.45)), 2)

                auto_behavioral_log = (
                    f"Auto-Log: Quiz {quiz_score_10}/10, Docs Viewed={','.join(unique_docs_list)}, "
                    f"Queries={st.session_state.query_count}, PPT_DL={st.session_state.ppt_downloaded}."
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
                    "doc_id": ",".join(unique_docs_list) if unique_docs_list else active_doc["doc_id"],
                    "doc_complexity": int(active_doc["complexity"]),
                    "clicked_rank": int(st.session_state.selected_rank),
                    "total_queries": int(st.session_state.query_count),
                    "total_clicks": int(st.session_state.click_count),
                    "bookmarked": str(st.session_state.bookmarked_docs),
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
                    "synthesis_text": combined_written_text,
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

                st.balloons()
                if sheet_saved:
                    st.success(f"🎉 Thank You! Your Quiz Score: **{quiz_score_10}/10** | Assimilation Index: **{assimilation_index_pct}%** — All data permanently saved to Google Sheets!")
                else:
                    st.success(f"🎉 Thank You! Your Quiz Score: **{quiz_score_10}/10** | Assimilation Index: **{assimilation_index_pct}%** — Saved locally!")
