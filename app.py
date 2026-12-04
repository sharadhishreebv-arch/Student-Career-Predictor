
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from groq import Groq
from streamlit_float import float_init

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from recommendation_engine import (
    career_details,
    interest_mapping,
    recommend_careers
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Career Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize floating containers
float_init()


# ==========================================
# 2. CUSTOM CSS
# ==========================================



st.markdown("""
<style>

.stApp {
    background-color: var(--background-color);
    color: var(--text-color);
}

.main-title {
    font-size: 52px;
    font-weight: 900;
    color: var(--text-color);
    line-height: 1.2;
}

.subtitle {
    font-size: 17px;
    color: var(--text-color);
    opacity: 0.75;
}

.section-heading {
    font-size: 24px;
    font-weight: 700;
}

/* WELCOME BANNER */

.welcome-banner {
    background: linear-gradient(120deg, #4F46E5, #9333EA);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin: 20px 0;
}

.welcome-banner h2 {
    color: white;
    font-size: 28px;
    margin-bottom: 10px;
}

.welcome-banner p {
    color: white;
    font-size: 16px;
    margin-bottom: 0;
}

/* CHATBOT BUTTON */

div[data-testid="stPopover"] > button {
    background-color: #2563eb !important;
    color: white !important;
    border-radius: 50% !important;
    width: 65px !important;
    height: 65px !important;
    min-width: 65px !important;
    padding: 0 !important;
    font-size: 27px !important;
    border: none !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.25) !important;
}

div[data-testid="stPopover"] > button:hover {
    background-color: #1d4ed8 !important;
    transform: scale(1.05);
}

/* DASHBOARD STATISTICS CARDS */

div[data-testid="stMetric"] {
    background: var(--secondary-background-color);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid rgba(128, 128, 128, 0.2);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
    transition: transform 0.2s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
}

div[data-testid="stMetricLabel"] {
    font-size: 16px;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    font-size: 30px;
    font-weight: 800;
}

/* MOBILE */

@media screen and (max-width: 600px) {

    div[data-testid="stPopover"] > button {
        width: 58px !important;
        height: 58px !important;
        min-width: 58px !important;
    }

    .main-title {
        font-size: 34px;
    }

    .welcome-banner {
        padding: 20px;
    }

    .welcome-banner h2 {
        font-size: 23px;
    }
}
/* CAREER CATEGORY CARDS */

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.10);
}

/* CAREER PREDICTOR DESIGN */

.predictor-hero {
    background: linear-gradient(120deg, #312E81, #6D28D9, #9333EA);
    padding: 30px;
    border-radius: 20px;
    margin: 10px 0 25px 0;
    color: white;
}

.predictor-hero h2 {
    color: white;
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 8px;
}

.predictor-hero p {
    color: #EDE9FE;
    font-size: 16px;
    margin-bottom: 0;
}

.predictor-label {
    font-size: 20px;
    font-weight: 750;
    margin-top: 10px;
    margin-bottom: 8px;
}

div[data-testid="stSelectbox"],
div[data-testid="stMultiSelect"] {
    border-radius: 12px;
}

div.stButton > button[kind="primary"] {
    border-radius: 12px;
    min-height: 50px;
    font-size: 17px;
    font-weight: 700;
}

div[data-testid="stProgressBar"] > div > div {
    border-radius: 20px;
}


</style>
""", unsafe_allow_html=True)



# ==========================================
# 3. LOAD DATASET AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("Career_Path_Dataset_with_Career.csv")


@st.cache_resource
def load_model():
    return joblib.load("career_model.pkl")


try:
    df = load_data()
    model = load_model()

except Exception as error:
    st.error(f"Could not load dataset or model: {error}")
    st.stop()


# ==========================================
# 4. CAREER INFORMATION
# ==========================================

career_descriptions = {
    "AI Researcher": "Research new Artificial Intelligence methods and develop intelligent systems.",
    "Deep Learning Engineer": "Build deep learning models using neural networks.",
    "Machine Learning Engineer": "Develop and deploy machine learning applications.",
    "Cybersecurity Analyst": "Monitor systems and protect organizations from cyber threats.",
    "Ethical Hacker": "Test computer systems to discover security weaknesses.",
    "Security Engineer": "Design and maintain secure computer systems.",
    "Business Analyst": "Study business requirements and use data to support decisions.",
    "Data Analyst": "Analyze data and create useful reports and dashboards.",
    "Data Scientist": "Use statistics and machine learning to solve data problems.",
    "Graphic Designer": "Create visual designs for brands and communication.",
    "Product Designer": "Design useful and attractive digital products.",
    "UI/UX Designer": "Create user-friendly digital experiences.",
    "Business Manager": "Manage business activities, teams and organizational goals.",
    "Operations Manager": "Improve daily business operations and processes.",
    "Project Manager": "Plan projects, manage teams and track project progress.",
    "Digital Marketing Specialist": "Promote products and services through digital platforms.",
    "Marketing Executive": "Plan and support marketing and promotional activities.",
    "SEO Analyst": "Improve website visibility in search engines.",
    "Backend Developer": "Build server-side applications, databases and APIs.",
    "Frontend Developer": "Create the visual parts of websites and applications.",
    "Full Stack Developer": "Develop both frontend and backend applications.",
    "Software Engineer": "Design, develop, test and maintain software."
}


career_projects = {
    "AI Researcher": [
        "AI Research Paper",
        "Neural Network Experiment",
        "Image Classification"
    ],
    "Deep Learning Engineer": [
        "Image Recognition",
        "Object Detection",
        "Deep Learning Classifier"
    ],
    "Machine Learning Engineer": [
        "Career Prediction",
        "Fraud Detection",
        "House Price Prediction"
    ],
    "Cybersecurity Analyst": [
        "Network Security Monitor",
        "Log Analysis",
        "Phishing Detection"
    ],
    "Ethical Hacker": [
        "Security Testing Lab",
        "Vulnerability Scanner",
        "Password Strength Checker"
    ],
    "Security Engineer": [
        "Secure Login System",
        "Network Monitoring",
        "Access Control System"
    ],
    "Business Analyst": [
        "Business Dashboard",
        "Customer Analysis",
        "Sales Report"
    ],
    "Data Analyst": [
        "Sales Dashboard",
        "Customer Analysis",
        "Data Visualization"
    ],
    "Data Scientist": [
        "Customer Segmentation",
        "Price Prediction",
        "Fraud Detection"
    ],
    "Graphic Designer": [
        "Poster Design",
        "Brand Identity",
        "Social Media Designs"
    ],
    "Product Designer": [
        "Mobile App Prototype",
        "Product Redesign",
        "User Research"
    ],
    "UI/UX Designer": [
        "Mobile App Design",
        "Website Redesign",
        "User Research"
    ],
    "Business Manager": [
        "Business Plan",
        "Business Performance Dashboard",
        "Market Research"
    ],
    "Operations Manager": [
        "Process Improvement",
        "Inventory Dashboard",
        "Operations Analysis"
    ],
    "Project Manager": [
        "Project Tracker",
        "Task Management System",
        "Project Timeline"
    ],
    "Digital Marketing Specialist": [
        "Digital Marketing Campaign",
        "Social Media Analytics",
        "SEO Report"
    ],
    "Marketing Executive": [
        "Marketing Campaign",
        "Customer Survey",
        "Brand Promotion"
    ],
    "SEO Analyst": [
        "SEO Audit",
        "Keyword Research",
        "Website Performance Report"
    ],
    "Backend Developer": [
        "REST API",
        "Library Management System",
        "Database Application"
    ],
    "Frontend Developer": [
        "Portfolio Website",
        "E-commerce Website",
        "Weather Application"
    ],
    "Full Stack Developer": [
        "Student Management System",
        "E-commerce Application",
        "Job Portal"
    ],
    "Software Engineer": [
        "Library Management System",
        "Task Manager",
        "Student Management System"
    ]
}


all_careers = list(career_details.keys())

all_technical_skills = sorted({
    skill
    for details in career_details.values()
    for skill in details["skills"]
})

all_soft_skills = sorted({
    skill
    for details in career_details.values()
    for skill in details["soft_skills"]
})


# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def calculate_skill_match(career, technical_skills, soft_skills):

    info = career_details[career]

    required_technical = info["skills"]
    required_soft = info["soft_skills"]

    matched_technical = [
        skill for skill in required_technical
        if skill in technical_skills
    ]

    matched_soft = [
        skill for skill in required_soft
        if skill in soft_skills
    ]

    total_required = len(required_technical) + len(required_soft)
    total_matched = len(matched_technical) + len(matched_soft)

    percentage = (
        total_matched / total_required * 100
        if total_required > 0 else 0
    )

    missing_technical = [
        skill for skill in required_technical
        if skill not in technical_skills
    ]

    missing_soft = [
        skill for skill in required_soft
        if skill not in soft_skills
    ]

    return {
        "percentage": percentage,
        "matched_technical": matched_technical,
        "matched_soft": matched_soft,
        "missing_technical": missing_technical,
        "missing_soft": missing_soft
    }


# ==========================================
# 6. GROQ AI CHATBOT FUNCTION
# ==========================================

def get_response(chat_history):

    try:
        client = Groq(
            api_key=st.secrets["GROQ_API_KEY"]
        )

        messages = [
            {
                "role": "system",
                "content": """
                You are an intelligent AI Career Assistant
                inside the Student Career Predictor application.

                Help students with:

                1. Artificial Intelligence
                2. Machine Learning
                3. Deep Learning
                4. Data Science
                5. Python and Java programming
                6. Projects
                7. Internships
                8. Placements
                9. Career guidance
                10. Skills and learning roadmaps

                Give answers in simple English.
                Explain difficult topics step by step.
                Understand spelling mistakes and informal questions.
                Remember the previous conversation and answer
                follow-up questions using the chat history.
                Give practical suggestions to students.
                Be friendly, encouraging and professional.
                """
            }
        ]

        messages.extend(chat_history)

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages,
            temperature=0.7,
            max_tokens=1200
        )

        return response.choices[0].message.content

    except Exception as error:
        return f"Chatbot error: {str(error)}"


# ==========================================
# 7. FLOATING CHATBOT - BOTTOM RIGHT
# ==========================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Create the chatbot inside a floating container
chat_container = st.container()

with chat_container:

    with st.popover(
        "🤖",
        help="Open or minimize Career Assistant"
    ):

        st.subheader("🤖 Career Assistant")
        st.caption("Your personal AI-powered career guide")
        st.divider()

        if not st.session_state.chat_history:
            st.info(
                "Hello! Welcome to Student Career Predictor. "
                "Ask me anything about AI, careers, projects or placements."
            )

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        with st.form(
            "floating_chat_form",
            clear_on_submit=True
        ):

            question = st.text_input(
                "Your question",
                placeholder="How can I become an AI Engineer?"
            )

            send = st.form_submit_button(
                "Send",
                use_container_width=True
            )

            if send and question.strip():

                st.session_state.chat_history.append({
                    "role": "user",
                    "content": question.strip()
                })

                with st.spinner("AI is thinking..."):
                    response = get_response(
                        st.session_state.chat_history
                    )

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response
                })

                st.rerun()

        if st.button(
            "🗑️ Clear Conversation",
            key="clear_chat",
            use_container_width=True
        ):
            st.session_state.chat_history = []
            st.rerun()


# Fix the entire chatbot container to the bottom-right
chat_container.float(
    """
    position: fixed;
    right: 25px;
    bottom: 25px;
    z-index: 999999;
    width: auto;
    """
)


# ==========================================
# 8. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎓 Student Career Predictor")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Career Predictor",
        "Career Insights",
        "Learning Roadmap",
        "Skill Gap Analyzer",
        "Model Evaluation"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-powered career guidance platform"
)

st.sidebar.caption(
    "22 Career Options | 7 Interest Categories"
)


# ==========================================
# 9. DASHBOARD
# ==========================================

if page == "Dashboard":

    # Main Title

    st.markdown(
        '<p class="main-title">🎓 Student Career Predictor</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Explore your skills. Discover your career.</p>',
        unsafe_allow_html=True
    )

    # Welcome Banner

    st.markdown("""
    <div class="welcome-banner">
        <h2>Welcome to Your Career Journey! 🚀</h2>
        <p>
            Discover your strengths, explore career opportunities,
            and build the skills needed for your dream career.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Dashboard Statistics

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "💼 Career Options",
            len(all_careers)
        )

    with col2:
        st.metric(
            "🎯 Interest Categories",
            len(interest_mapping)
        )

    with col3:
        st.metric(
            "📊 Dataset Records",
            f"{len(df):,}"
        )

    st.divider()

    # Explore Career Categories

    st.subheader("🎯 Explore Career Categories")

    st.write(
        "Discover different career fields and explore "
        "the opportunities available in each field."
    )

    category_info = {
        "Artificial Intelligence & Machine Learning": {
            "icon": "🤖",
            "description": "Build intelligent systems using AI, ML and Deep Learning."
        },
        "Data Science": {
            "icon": "📊",
            "description": "Analyze data and discover useful insights."
        },
        "Cybersecurity": {
            "icon": "🔐",
            "description": "Protect networks, systems and digital information."
        },
        "Software Development": {
            "icon": "💻",
            "description": "Build websites, applications and software."
        },
        "Design": {
            "icon": "🎨",
            "description": "Create attractive and user-friendly digital experiences."
        },
        "Management": {
            "icon": "📈",
            "description": "Manage projects, teams and business operations."
        },
        "Marketing": {
            "icon": "📢",
            "description": "Promote brands, products and services."
        }
    }

    for interest, careers in interest_mapping.items():

        info = category_info.get(interest, {
            "icon": "🎯",
            "description": "Explore career opportunities in this field."
        })

        with st.container(border=True):

            st.markdown(
                f"### {info['icon']} {interest}"
            )

            st.write(info["description"])

            st.caption(
                f"{len(careers)} career options"
            )

            with st.expander("Explore careers"):

                for career in careers:
                    st.write(f"• **{career}**")

                    st.caption(
                        career_descriptions.get(career, "")
                    )

    st.divider()

    # About This Project

    st.subheader("🚀 About Student Career Predictor")

    st.write(
        "Student Career Predictor is an AI-powered career "
        "guidance platform designed to help students discover "
        "suitable career opportunities based on their interests, "
        "technical skills and soft skills."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### ✨ Key Features")

        st.write("🎯 Career recommendations")
        st.write("📊 Career insights and analysis")
        st.write("📚 Personalized learning roadmaps")
        st.write("🔍 Technical and soft skill gap analysis")
        st.write("🤖 AI-powered career assistant")

    with col2:

        st.markdown("### 🛠️ Technologies Used")

        st.write("🐍 Python")
        st.write("🌐 Streamlit")
        st.write("🧠 Scikit-learn")
        st.write("📊 Pandas and Matplotlib")
        st.write("🤖 Groq AI")

    st.divider()

    st.info(
        "Our goal is to help students understand their strengths, "
        "identify skill gaps and prepare for their dream careers."
    )


# ==========================================
# 10. CAREER PREDICTOR
# ==========================================


elif page == "Career Predictor":

    # PAGE HEADER

    st.markdown("""
    <div class="predictor-hero">
        <h2>🚀 Find Your Future Career</h2>
        <p>
            Discover career opportunities that match your interests,
            technical skills and personal strengths.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # STEP 1: INTEREST

    with st.container(border=True):

        st.markdown(
            '<p class="predictor-label">🎯 Step 1: Choose Your Interest</p>',
            unsafe_allow_html=True
        )

        st.write("Which career field are you interested in?")

        interest = st.selectbox(
            "Select your preferred field",
            options=list(interest_mapping.keys()),
            label_visibility="collapsed"
        )

    # STEP 2 AND 3: SKILLS

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown(
                '<p class="predictor-label">💻 Step 2: Technical Skills</p>',
                unsafe_allow_html=True
            )

            st.write("Select the technical skills you know.")

            technical_skills = st.multiselect(
                "Choose technical skills",
                options=all_technical_skills,
                placeholder="Search and select skills...",
                label_visibility="collapsed"
            )

            st.caption(
                f"✅ {len(technical_skills)} skills selected"
            )

    with col2:

        with st.container(border=True):

            st.markdown(
                '<p class="predictor-label">🤝 Step 3: Soft Skills</p>',
                unsafe_allow_html=True
            )

            st.write("Select your personal strengths.")

            soft_skills = st.multiselect(
                "Choose soft skills",
                options=all_soft_skills,
                placeholder="Search and select skills...",
                label_visibility="collapsed"
            )

            st.caption(
                f"✅ {len(soft_skills)} skills selected"
            )

    st.write("")

    # STEP 4: GENERATE RECOMMENDATIONS

    _, button_col, _ = st.columns([1, 2, 1])

    with button_col:

        find_career = st.button(
            "🚀 Discover My Career",
            type="primary",
            use_container_width=True
        )

    if find_career:

        if not technical_skills and not soft_skills:

            st.warning(
                "Please select at least one technical skill "
                "or soft skill before continuing."
            )

        else:

            results = recommend_careers(
                interest,
                technical_skills,
                soft_skills
            )

            if results:

                st.divider()

                st.markdown("## 🏆 Your Career Recommendations")

                st.write(
                    "Here are the careers ranked using your "
                    "selected interests and skills."
                )

                # DISPLAY RECOMMENDATIONS

                for index, result in enumerate(results, start=1):

                    career = result["Career"]

                    skill_match = calculate_skill_match(
                        career,
                        technical_skills,
                        soft_skills
                    )

                    percentage = skill_match["percentage"]

                    # CAREER RESULT CARD

                    with st.container(border=True):

                        if index == 1:

                            st.markdown(
                                "### 🥇 Top Recommended Career"
                            )

                        else:

                            st.markdown(
                                f"### {index}. {career}"
                            )

                        st.markdown(
                            f"## {career}"
                        )

                        st.write(
                            career_descriptions.get(
                                career,
                                "Explore this career opportunity."
                            )
                        )

                        # MATCH SCORE

                        score_col, label_col = st.columns([1, 2])

                        with score_col:

                            st.metric(
                                "Skill Match",
                                f"{percentage:.1f}%"
                            )

                        with label_col:

                            st.write("**Your career skill match**")

                            st.progress(
                                max(0.0, min(1.0, percentage / 100))
                            )

                        st.divider()

                        # SKILL ANALYSIS

                        st.markdown("#### 📊 Your Skill Analysis")

                        skill_col1, skill_col2 = st.columns(2)

                        with skill_col1:

                            st.markdown("**<text></text>**".replace("<text></text>", "✅ Matching Skills"))

                            if skill_match["matched_technical"]:
                                st.caption("Technical skills")

                                for skill in skill_match["matched_technical"]:
                                    st.write(f"✓ {skill}")

                            if skill_match["matched_soft"]:
                                st.caption("Soft skills")

                                for skill in skill_match["matched_soft"]:
                                    st.write(f"✓ {skill}")

                            if not skill_match["matched_technical"] and not skill_match["matched_soft"]:
                                st.write("No matching skills yet.")

                        with skill_col2:

                            st.markdown("**📚 Skills to Improve**")

                            if skill_match["missing_technical"]:
                                st.caption("Technical skills")

                                for skill in skill_match["missing_technical"]:
                                    st.write(f"• {skill}")

                            if skill_match["missing_soft"]:
                                st.caption("Soft skills")

                                for skill in skill_match["missing_soft"]:
                                    st.write(f"• {skill}")

                            if not skill_match["missing_technical"] and not skill_match["missing_soft"]:
                                st.write("You have all the listed skills!")

                        st.divider()

                        # PROJECT SUGGESTIONS

                        st.markdown("#### 🛠️ Projects to Build")

                        projects = career_projects.get(career, [])

                        if projects:

                            for project_number, project in enumerate(projects, start=1):

                                st.write(
                                    f"**Project {project_number}:** {project}"
                                )

                        else:

                            st.write(
                                "Explore beginner projects related to this career."
                            )

                st.divider()

                st.success(
                    "Your career analysis is complete! "
                    "Explore the Learning Roadmap page to continue "
                    "developing your skills."
                )

                st.info(
                    "These recommendations are guidance based on "
                    "your selected interests and skills. They do not "
                    "guarantee career suitability."
                )

            else:

                st.warning(
                    "No recommendations found. Please try different skills."
                )

    else:

        st.info(
            "👆 Select your interests and skills, then click "
            "'Discover My Career' to generate your recommendations."
        )


# ==========================================
# 11. CAREER INSIGHTS
# ==========================================

elif page == "Career Insights":

    # PAGE HEADER

    st.markdown("""
    <div class="predictor-hero">
        <h2>📊 Explore Career Insights</h2>
        <p>
            Understand career responsibilities, discover required skills
            and explore projects to build your future.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # CAREER SELECTION

    with st.container(border=True):

        st.markdown("### 🎯 Choose Your Career")

        selected_career = st.selectbox(
            "Select a career to explore",
            all_careers
        )

    st.write("")

    # CAREER OVERVIEW

    st.markdown("## 💼 Career Overview")

    with st.container(border=True):

        st.markdown(f"### 🚀 {selected_career}")

        st.write(
            career_descriptions.get(
                selected_career,
                "Explore this career and its opportunities."
            )
        )

    st.divider()

    # REQUIRED SKILLS

    st.markdown("## 🧠 Skills Required")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 💻 Technical Skills")

            technical_skills = career_details[selected_career]["skills"]

            st.metric(
                "Required Technical Skills",
                len(technical_skills)
            )

            for skill in technical_skills:
                st.write(f"✅ {skill}")

    with col2:

        with st.container(border=True):

            st.markdown("### 🌟 Soft Skills")

            soft_skills = career_details[selected_career]["soft_skills"]

            st.metric(
                "Important Soft Skills",
                len(soft_skills)
            )

            for skill in soft_skills:
                st.write(f"⭐ {skill}")

    st.divider()

    # PROJECT IDEAS

    st.markdown("## 🚀 Recommended Projects")

    st.write(
        "Build these projects to gain practical experience "
        "and strengthen your portfolio."
    )

    projects = career_projects.get(selected_career, [])

    if projects:

        project_columns = st.columns(2)

        for index, project in enumerate(projects):

            with project_columns[index % 2]:

                with st.container(border=True):

                    st.markdown(f"### 💡 Project {index + 1}")

                    st.write(project)

    else:

        st.info(
            "Project suggestions for this career will be added soon."
        )

    st.divider()

    # CAREER PREPARATION TIP

    st.markdown("## 🎯 Career Preparation Tip")

    st.info(
        f"To prepare for a career as a {selected_career}, "
        "focus on learning the required technical skills, "
        "improving your communication and problem-solving abilities, "
        "and building practical projects."
    )


# ==========================================
# 12. LEARNING ROADMAP
# ==========================================

elif page == "Learning Roadmap":

    # PAGE HEADER

    st.markdown("""
    <div class="predictor-hero">
        <h2>🗺️ Your Career Learning Roadmap</h2>
        <p>
            Follow a structured learning journey, develop important skills,
            build projects and prepare for placements.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # CAREER SELECTION

    with st.container(border=True):

        st.markdown("### 🎯 Select Your Target Career")

        selected_career = st.selectbox(
            "Choose the career you want to prepare for",
            all_careers
        )

    skills = career_details[selected_career]["skills"]
    soft_skills = career_details[selected_career]["soft_skills"]
    projects = career_projects.get(selected_career, [])

    st.divider()

    st.markdown(f"## 🚀 Roadmap for {selected_career}")

    st.write(
        "Complete each phase step by step to prepare for your target career."
    )

    # PROGRESS TRACKER

    if "roadmap_completed" not in st.session_state:
        st.session_state.roadmap_completed = {}

    roadmap_key = selected_career

    if roadmap_key not in st.session_state.roadmap_completed:
        st.session_state.roadmap_completed[roadmap_key] = []

    completed = st.session_state.roadmap_completed[roadmap_key]

    total_tasks = (
        len(skills)
        + len(soft_skills)
        + len(projects)
        + 8
    )

    progress = (
        len(completed) / total_tasks
        if total_tasks > 0 else 0
    )

    with st.container(border=True):

        st.markdown("### 📊 Your Learning Progress")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Completed Tasks",
                f"{len(completed)} / {total_tasks}"
            )

        with col2:
            st.metric(
                "Overall Progress",
                f"{progress * 100:.1f}%"
            )

        st.progress(progress)

    st.divider()

    # PHASE 1

    st.markdown("### 📘 Phase 1: Technical Fundamentals")

    st.write(
        "Learn the technical skills required for your selected career."
    )

    with st.container(border=True):

        for skill in skills:

            task_id = f"{selected_career}_technical_{skill}"

            checked = st.checkbox(
                skill,
                value=task_id in completed,
                key=f"roadmap_{task_id}"
            )

            if checked and task_id not in completed:
                completed.append(task_id)

            elif not checked and task_id in completed:
                completed.remove(task_id)

    st.divider()

    # PHASE 2

    st.markdown("### 🌟 Phase 2: Professional Skills")

    st.write(
        "Improve your communication, teamwork and other professional abilities."
    )

    with st.container(border=True):

        for skill in soft_skills:

            task_id = f"{selected_career}_soft_{skill}"

            checked = st.checkbox(
                skill,
                value=task_id in completed,
                key=f"roadmap_{task_id}"
            )

            if checked and task_id not in completed:
                completed.append(task_id)

            elif not checked and task_id in completed:
                completed.remove(task_id)

    st.divider()

    # PHASE 3

    st.markdown("### 🚀 Phase 3: Build Practical Projects")

    st.write(
        "Apply your knowledge by creating real-world projects."
    )

    with st.container(border=True):

        if projects:

            for project in projects:

                task_id = f"{selected_career}_project_{project}"

                checked = st.checkbox(
                    project,
                    value=task_id in completed,
                    key=f"roadmap_{task_id}"
                )

                if checked and task_id not in completed:
                    completed.append(task_id)

                elif not checked and task_id in completed:
                    completed.remove(task_id)

        else:

            st.info("Project suggestions will be added soon.")

    st.divider()

    # PHASE 4

    st.markdown("### 💼 Phase 4: Placement Preparation")

    st.write(
        "Prepare for technical interviews, aptitude tests and job applications."
    )

    placement_steps = [
        "Practise Data Structures and Algorithms.",
        "Learn SQL and DBMS.",
        "Prepare aptitude and reasoning.",
        "Improve communication skills.",
        "Build a GitHub portfolio.",
        "Prepare your resume.",
        "Apply for internships and jobs.",
        "Practise technical interviews."
    ]

    with st.container(border=True):

        for step in placement_steps:

            task_id = f"{selected_career}_placement_{step}"

            checked = st.checkbox(
                step,
                value=task_id in completed,
                key=f"roadmap_{task_id}"
            )

            if checked and task_id not in completed:
                completed.append(task_id)

            elif not checked and task_id in completed:
                completed.remove(task_id)

    st.divider()

    # FINAL PROGRESS

    progress = len(completed) / total_tasks if total_tasks > 0 else 0

    st.markdown("## 🏆 Roadmap Summary")

    st.metric(
        "Your Completion",
        f"{progress * 100:.1f}%"
    )

    st.progress(progress)

    if progress == 1:
        st.success(
            "🎉 Congratulations! You have completed all roadmap tasks."
        )

    elif progress >= 0.5:
        st.success(
            "Great progress! Keep learning and completing your tasks."
        )

    else:
        st.info(
            "Start with Phase 1 and complete each task one by one."
        )

    if st.button("🔄 Reset Roadmap Progress"):

        st.session_state.roadmap_completed[roadmap_key] = []

        st.rerun()

    st.info(
        "💡 Tip: Practise consistently, build projects and upload "
        "your completed work to GitHub."
    )

# ==========================================
# 13. SKILL GAP ANALYZER
# ==========================================


elif page == "Skill Gap Analyzer":

    # PAGE HEADER

    st.markdown("""
    <div class="predictor-hero">
        <h2>📊 Personalized Skill Gap Analyzer</h2>
        <p>
            Evaluate your current skills, identify areas for improvement
            and create a plan to reach your career goals.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # CAREER SELECTION

    with st.container(border=True):

        st.markdown("### 🎯 Choose Your Target Career")

        selected_career = st.selectbox(
            "Select your target career",
            all_careers
        )

    required_skills = career_details[selected_career]["skills"]

    st.divider()

    # SKILL LEVEL INPUT

    st.markdown("## 💻 Evaluate Your Technical Skills")

    st.write(
        "Rate your current knowledge of each skill using the sliders."
    )

    st.caption(
        "0 = Beginner | 50 = Intermediate | 100 = Very Confident"
    )

    current_levels = {}

    col1, col2 = st.columns(2)

    for index, skill in enumerate(required_skills):

        with (col1 if index % 2 == 0 else col2):

            with st.container(border=True):

                st.markdown(f"**{skill}**")

                current_levels[skill] = st.slider(
                    f"Your knowledge of {skill}",
                    min_value=0,
                    max_value=100,
                    value=30,
                    key=f"gap_{selected_career}_{skill}"
                )

                st.caption(
                    f"Current knowledge: {current_levels[skill]}%"
                )

    st.divider()

    # ANALYZE BUTTON

    _, button_col, _ = st.columns([1, 2, 1])

    with button_col:

        analyze = st.button(
            "📈 Analyze My Skill Gaps",
            type="primary",
            use_container_width=True
        )

    if analyze:

        target = 75

        results = []

        for skill in required_skills:

            current = current_levels[skill]
            gap = max(target - current, 0)

            results.append({
                "Skill": skill,
                "Current Level": current,
                "Target Level": target,
                "Skill Gap": gap
            })

        results_df = pd.DataFrame(results)

        st.divider()

        # REPORT SUMMARY

        st.markdown("## 📋 Your Skill Gap Report")

        st.write(
            f"Your skill assessment for **{selected_career}**."
        )

        average_level = results_df["Current Level"].mean()

        skills_to_improve = int(
            (results_df["Skill Gap"] > 0).sum()
        )

        skills_at_target = int(
            (results_df["Skill Gap"] == 0).sum()
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "📊 Average Skill Level",
                f"{average_level:.1f}%"
            )

        with col2:

            st.metric(
                "📚 Skills to Improve",
                skills_to_improve
            )

        with col3:

            st.metric(
                "🏆 Skills at Target",
                skills_at_target
            )

        st.divider()

        # SKILL GAP TABLE

        st.markdown("### 📑 Detailed Skill Assessment")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # VISUAL PROGRESS

        st.markdown("## 📈 Your Skill Progress")

        for _, row in results_df.iterrows():

            st.markdown(f"**{row['Skill']}**")

            st.progress(
                row["Current Level"] / 100
            )

            col1, col2, col3 = st.columns(3)

            col1.caption(
                f"Current: {row['Current Level']}%"
            )

            col2.caption(
                f"Target: {row['Target Level']}%"
            )

            col3.caption(
                f"Gap: {row['Skill Gap']}%"
            )

        st.divider()

        # IMPROVEMENT SUGGESTIONS

        st.markdown("## 💡 Personalized Improvement Suggestions")

        for _, row in results_df.iterrows():

            if row["Skill Gap"] > 0:

                with st.container(border=True):

                    st.markdown(
                        f"### 📘 Improve {row['Skill']}"
                    )

                    st.write(
                        f"Your current level is {row['Current Level']}%. "
                        f"Try to reach the suggested target of {target}%."
                    )

                    st.write(
                        f"**Suggested action:** Practise {row['Skill']}, "
                        "follow tutorials and build a small project."
                    )

            else:

                st.success(
                    f"✅ {row['Skill']}: You have reached the suggested target!"
                )

        st.divider()

        # DOWNLOAD REPORT

        st.markdown("## 📥 Download Your Report")

        report = (
            f"SKILL GAP ANALYSIS REPORT\n"
            f"=========================\n\n"
            f"Target Career: {selected_career}\n"
            f"Average Skill Level: {average_level:.1f}%\n"
            f"Skills to Improve: {skills_to_improve}\n"
            f"Skills at Target: {skills_at_target}\n\n"
            f"{results_df.to_string(index=False)}"
        )

        st.download_button(
            "⬇️ Download Skill Gap Report",
            data=report,
            file_name="Skill_Gap_Report.txt",
            mime="text/plain",
            use_container_width=True
        )

        st.caption(
            "Note: The 75% target is an illustrative learning goal, "
            "not a scientifically validated career requirement."
        )

    else:

        st.info(
            "👆 Rate your skills and click 'Analyze My Skill Gaps' "
            "to generate your personalized report."
        )

# ==========================================
# 14. MODEL EVALUATION
# ==========================================

elif page == "Model Evaluation":

    # PAGE HEADER

    st.markdown("""
    <div class="predictor-hero">
        <h2>📈 Machine Learning Model Evaluation</h2>
        <p>
            Evaluate the performance of your Random Forest model
            using classification metrics and a confusion matrix.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "This page evaluates the saved model using the same "
        "80:20 train-test split used during training."
    )

    # PREPARE DATA

    X = df[["Fields_of_Interest"]]
    y = df["Suggested_Career_Path"]

    valid = X["Fields_of_Interest"].notna() & y.notna()

    X = X.loc[valid]
    y = y.loc[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # MODEL PREDICTION

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    # EVALUATION SUMMARY

    st.markdown("## 📊 Model Performance Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "📚 Training Records",
            f"{len(X_train):,}"
        )

    with col2:
        st.metric(
            "🧪 Testing Records",
            f"{len(X_test):,}"
        )

    with col3:
        st.metric(
            "🎯 Test Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    st.divider()

    # CLASSIFICATION REPORT

    st.markdown("## 📋 Classification Report")

    st.write(
        "The classification report shows how well the model "
        "predicts each career category."
    )

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.style.format("{:.2f}"),
        use_container_width=True
    )

    st.caption(
        "Precision: Correctness of positive predictions. "
        "Recall: How many actual cases were identified. "
        "F1-score: Balance between precision and recall."
    )

    st.divider()

    # CONFUSION MATRIX

    st.markdown("## 🔍 Confusion Matrix")

    st.write(
        "The confusion matrix compares actual career labels "
        "with the careers predicted by the model."
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=model.classes_
    )

    fig, ax = plt.subplots(figsize=(14, 10))

    image = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(len(model.classes_)))
    ax.set_yticks(range(len(model.classes_)))

    ax.set_xticklabels(
        model.classes_,
        rotation=90,
        fontsize=8
    )

    ax.set_yticklabels(
        model.classes_,
        fontsize=8
    )

    ax.set_xlabel("Predicted Career")
    ax.set_ylabel("Actual Career")

    ax.set_title("Random Forest Confusion Matrix")

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # MODEL INTERPRETATION

    st.markdown("## 🧠 Understanding Model Performance")

    if accuracy >= 0.70:

        st.success(
            f"The model achieved {accuracy * 100:.2f}% accuracy "
            "on the test dataset."
        )

    elif accuracy >= 0.40:

        st.info(
            f"The model achieved {accuracy * 100:.2f}% accuracy "
            "on the test dataset. There is room for improvement."
        )

    else:

        st.warning(
            f"The model achieved {accuracy * 100:.2f}% accuracy "
            "on the test dataset. Its predictions have significant "
            "limitations and should be interpreted carefully."
        )

    st.markdown("### 📌 Important Observations")

    st.write("• The model uses Fields_of_Interest as its input feature.")

    st.write("• Random Forest is the machine learning algorithm.")

    st.write("• The dataset is divided into 80% training and 20% testing data.")

    st.write("• Accuracy and classification metrics measure performance on the test dataset.")

    st.warning(
        "The dataset contains synthetic career records. "
        "The evaluation measures performance on this dataset "
        "and does not establish real-world career prediction accuracy. "
        "The model is better suited to broad interest-category analysis "
        "than distinguishing individual careers."
    )


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "🎓 Student Career Predictor | "
    "Machine Learning and Skill-Based Career Recommendation System"
)
