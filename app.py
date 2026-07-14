import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="AI Document Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>

/* Hide Streamlit Branding */
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

/* Background */
.stApp{
background:
linear-gradient(
135deg,
#0f172a 0%,
#1e293b 40%,
#312e81 100%);
color:white;
}

/* Hero Card */
.hero{
background:rgba(255,255,255,0.08);
backdrop-filter:blur(20px);
padding:30px;
border-radius:22px;
box-shadow:0 10px 40px rgba(0,0,0,.35);
margin-bottom:25px;
}

/* Glass Card */
.glass{
background:rgba(255,255,255,0.08);
backdrop-filter:blur(20px);
padding:25px;
border-radius:20px;
box-shadow:0 8px 30px rgba(0,0,0,.30);
}

/* Title */
.title{
font-size:52px;
font-weight:800;
text-align:center;
color:white;
margin-bottom:5px;
}

/* Subtitle */
.subtitle{
text-align:center;
font-size:20px;
color:#d1d5db;
margin-bottom:25px;
}

/* Category Cards */
.category{
background:white;
border-radius:15px;
padding:18px;
text-align:center;
font-size:22px;
font-weight:bold;
color:#111827;
transition:.3s;
box-shadow:0 5px 18px rgba(0,0,0,.25);
}

.category:hover{
transform:translateY(-5px);
}

/* Button */
.stButton>button{
width:100%;
height:60px;
border:none;
border-radius:15px;
background:linear-gradient(90deg,#06b6d4,#3b82f6);
color:white;
font-size:22px;
font-weight:bold;
transition:0.3s;
}

.stButton>button:hover{
transform:scale(1.02);
box-shadow:0 10px 25px rgba(0,0,0,.25);
}

/* Text Area */
textarea{
font-size:18px !important;
}

/* Metric */
[data-testid="stMetric"]{
background:rgba(255,255,255,0.08);
padding:20px;
border-radius:15px;
}

/* Footer */
.footer{
text-align:center;
font-size:15px;
color:#d1d5db;
padding-top:25px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# HERO SECTION
# -----------------------------

st.markdown("""
<div class="hero">

<div class="title">
🤖 AI Document Classifier
</div>

<div class="subtitle">
Intelligent Document Classification using Machine Learning,
Natural Language Processing and Streamlit
</div>

</div>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:

    st.title("⚙ Project")

    st.success("Status: Ready")

    st.write("---")

    st.subheader("Technologies")

    st.write("🐍 Python")
    st.write("🧠 Scikit-Learn")
    st.write("📄 TF-IDF")
    st.write("🤖 Naive Bayes")
    st.write("📊 Plotly")
    st.write("🎨 Streamlit")

    st.write("---")

    st.subheader("Dataset")

    st.info("1200 Documents")

    st.subheader("Categories")

    st.write("🏏 Sports")
    st.write("💻 Technology")
    st.write("🏛 Politics")
    st.write("💼 Business")
    # -----------------------------
# CATEGORY CARDS
# -----------------------------

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        "<div class='category'>🏏<br>Sports</div>",
        unsafe_allow_html=True
    )

with c2:
    st.markdown(
        "<div class='category'>💻<br>Technology</div>",
        unsafe_allow_html=True
    )

with c3:
    st.markdown(
        "<div class='category'>🏛<br>Politics</div>",
        unsafe_allow_html=True
    )

with c4:
    st.markdown(
        "<div class='category'>💼<br>Business</div>",
        unsafe_allow_html=True
    )

st.write("")
st.write("")

# -----------------------------
# MAIN LAYOUT
# -----------------------------

left, right = st.columns([2, 1])

# -----------------------------
# INPUT SECTION
# -----------------------------

with left:

    st.markdown("<div class='glass'>", unsafe_allow_html=True)

    st.subheader("📄 Enter Document")

    text = st.text_area(
        "",
        height=260,
        placeholder="Example:\n\nPython is widely used for Artificial Intelligence and Machine Learning."
    )

    predict = st.button("🚀 Analyze Document")

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# INFORMATION PANEL
# -----------------------------

with right:

    st.markdown("<div class='glass'>", unsafe_allow_html=True)

    st.subheader("ℹ About")

    st.write(
        """
This AI model classifies text into one of four categories.

The prediction is made using:

- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Machine Learning
        """
    )

    st.success("Model Loaded Successfully")

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# PREDICTION
# -----------------------------

if predict:

    if text.strip() == "":

        st.warning("⚠ Please enter some text.")

    else:

        prediction = model.predict([text])[0]

        probabilities = model.predict_proba([text])[0]

        labels = model.classes_

        confidence = probabilities.max() * 100

        emoji = {
            "Sports": "🏏",
            "Technology": "💻",
            "Politics": "🏛",
            "Business": "💼"
        }

        st.write("")
        st.write("")

        st.success(
            f"## Prediction: {emoji[prediction]} {prediction}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.progress(int(confidence))
                # -----------------------------
        # Probability DataFrame
        # -----------------------------

        df = pd.DataFrame({
            "Category": labels,
            "Probability": probabilities * 100
        })

        st.write("")
        st.subheader("📊 Prediction Probabilities")

        fig = px.bar(
            df,
            x="Category",
            y="Probability",
            color="Probability",
            color_continuous_scale="Blues",
            text=df["Probability"].round(2)
        )

        fig.update_layout(
            height=420,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            title="Confidence by Category",
            title_x=0.5
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.write("")

        # -----------------------------
        # Probability Table
        # -----------------------------

        st.subheader("📋 Detailed Results")

        df = df.sort_values(
            by="Probability",
            ascending=False
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.write("")

        # -----------------------------
        # Best Category Card
        # -----------------------------

        best = df.iloc[0]

        st.info(
            f"""
### 🎯 Best Match

**Category:** {best['Category']}

**Confidence:** {best['Probability']:.2f}%
"""
        )

# -----------------------------
# Footer
# -----------------------------

st.write("")
st.write("")

st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("📄 Documents", "1200")

with col2:
    st.metric("🏷 Categories", "4")

with col3:
    st.metric("🤖 Model", "Naive Bayes")

st.markdown(
"""
<div class='footer'>

Made with ❤️ using

Python • Scikit-Learn • TF-IDF • Plotly • Streamlit

</div>
""",
unsafe_allow_html=True
)