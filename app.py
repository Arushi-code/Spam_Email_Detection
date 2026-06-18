# pyrefly: ignore [missing-import]
import streamlit as st
# pyrefly: ignore [missing-import]
import joblib
import string
import re
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config for a premium layout
st.set_page_config(
    page_title="📧 Smart Email Security Analyzer",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling using CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Glassmorphism containers */
.card {
    background: rgba(255, 255, 255, 0.7);
    border-radius: 16px;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.05);
    backdrop-filter: blur(5px);
    -webkit-backdrop-filter: blur(5px);
    border: 1px solid rgba(255, 255, 255, 0.3);
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}

.dark-card {
    background: rgba(15, 23, 42, 0.05);
    border-radius: 16px;
    padding: 1.5rem;
    border: 1px solid rgba(0, 0, 0, 0.05);
    margin-bottom: 1.5rem;
}

/* Header style */
.main-title {
    font-size: 2.75rem;
    font-weight: 800;
    background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 50%, #10B981 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.2rem;
    letter-spacing: -0.025em;
}

.sub-title {
    font-size: 1.1rem;
    color: #4B5563;
    text-align: center;
    margin-bottom: 2rem;
    font-weight: 400;
}

/* Prediction boxes */
.result-container {
    border-radius: 12px;
    padding: 1.25rem;
    font-size: 1.3rem;
    font-weight: 700;
    text-align: center;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.03);
    margin-bottom: 1rem;
}

.result-spam {
    background-color: #FEF2F2;
    color: #DC2626;
    border: 1.5px solid #FCA5A5;
}

.result-ham {
    background-color: #ECFDF5;
    color: #059669;
    border: 1.5px solid #6EE7B7;
}

/* Word highlight tags */
.word-highlight {
    display: inline-block;
    padding: 0.15rem 0.45rem;
    border-radius: 6px;
    margin: 0.1rem 0.15rem;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.2s ease;
}

.word-spam {
    background-color: rgba(239, 68, 68, 0.15);
    color: #DC2626;
    border-bottom: 2px solid #EF4444;
}

.word-ham {
    background-color: rgba(16, 185, 129, 0.15);
    color: #059669;
    border-bottom: 2px solid #10B981;
}

.word-neutral {
    color: #374151;
}

/* Stat badges */
.stat-badge {
    background-color: #F3F4F6;
    padding: 0.5rem 1rem;
    border-radius: 9999px;
    font-size: 0.85rem;
    font-weight: 600;
    color: #4B5563;
    display: inline-block;
    margin-right: 0.5rem;
    border: 1px solid #E5E7EB;
}

</style>
""", unsafe_allow_html=True)

# Load resources
@st.cache_resource
def load_resources():
    try:
        nb_model = joblib.load("nb_model.pkl")
        svm_model = joblib.load("svm_model.pkl")
        vectorizer = joblib.load("tfidf_vectorizer.pkl")
        return nb_model, svm_model, vectorizer
    except Exception:
        try:
            model = joblib.load("spam_classifier_model.pkl")
            vectorizer = joblib.load("tfidf_vectorizer.pkl")
            # If only best model exists, map both to it as a fallback
            return model, model, vectorizer
        except Exception:
            return None, None, None

nb_model, svm_model, vectorizer = load_resources()

@st.cache_data
def load_dataset():
    if os.path.exists("data/emails.csv"):
        return pd.read_csv("data/emails.csv")
    return None

# Load NLTK stop words and lemmatizer matching notebook
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    STOPWORDS = set(stopwords.words("english"))
    STOPWORDS.discard("won")
    lemmatizer = WordNetLemmatizer()
    USE_NLTK = True
except Exception:
    FALLBACK_STOPWORDS = set('''
    a about above after again against all am an and any are aren't as at be
    because been before being below between both but by can't cannot could
    couldn't did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he he'd he'll he's
    her here here's hers herself him himself his how how's i i'd i'll i'm i've
    if in into is isn't it it's its itself let's me more most mustn't my myself
    no nor not of off on once only or other ought our ours ourselves out over
    own same shan't she she'd she'll she's should shouldn't so some such than
    that that's the their theirs them themselves then there there's these they
    they'd they'll they're they've this those through to too under until up
    very was wasn't we we'd we'll we're we've were weren't what what's when
    when's where where's which while who who's whom why why's with won't would
    wouldn't you you'd you'll you're you've your yours yourself yourselves
    '''.split())
    STOPWORDS = FALLBACK_STOPWORDS
    STOPWORDS.discard("won")
    lemmatizer = None
    USE_NLTK = False

def clean_text(text):
    text = str(text).lower()
    text = re.sub(f"[{string.punctuation}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    tokens = text.split()
    if USE_NLTK:
        tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in STOPWORDS]
    else:
        tokens = [word for word in tokens if word not in STOPWORDS]
    return " ".join(tokens)

# Helper function to get word weight for SVM or NB
def get_word_weight(word, model_name):
    clean_w = clean_text(word)
    if not clean_w or vectorizer is None:
        return 0.0
    
    vocab_idx = vectorizer.vocabulary_.get(clean_w)
    if vocab_idx is None:
        return 0.0
        
    if model_name == "Linear SVM" and svm_model is not None:
        return svm_model.coef_[0][vocab_idx]
    elif model_name == "Multinomial Naive Bayes" and nb_model is not None:
        # relative log-probability diff: log(P(w|spam)) - log(P(w|ham))
        return nb_model.feature_log_prob_[1][vocab_idx] - nb_model.feature_log_prob_[0][vocab_idx]
    return 0.0

# Render title
st.markdown('<div class="main-title">📧 Spam Email Shield</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">An Intelligent NLP & Machine Learning System for Email Classification</div>', unsafe_allow_html=True)

if vectorizer is None or (nb_model is None and svm_model is None):
    st.error("Model pickles not found! Please run the training pipeline first.")
else:
    # Sidebar
    st.sidebar.markdown("### 🛠️ Configuration")
    
    # Model Selector
    selected_model_name = st.sidebar.selectbox(
        "Choose Classifier Model",
        ["Linear SVM", "Multinomial Naive Bayes", "Compare Both"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💡 Quick Presets")
    st.sidebar.caption("Click any template to load it instantly:")
    
    presets = {
        "🎁 Gift Winner": "Congratulations! You've been selected as our weekly $1000 Walmart Gift Card winner. Click here to claim your prize immediately! Verification code: WAL993.",
        "🏦 Security Alert": "URGENT: Your Chase bank account has been locked due to suspicious login attempts. Please click the link to verify your identity and restore access: http://chase-secure-verify.net/account",
        "📅 Team Sync": "Hi team, let's schedule a brief 15-minute sync tomorrow morning at 10 AM to discuss our progress on the marketing slides. Let me know if you are free.",
        "📝 Draft Report": "Hey, I completed the draft proposal for the new project. It is attached below. Please read it over and let me know if we need to add anything before Friday.",
    }
    
    # Use session state to handle preset loads
    if "email_input" not in st.session_state:
        st.session_state.email_input = ""
        
    for name, content in presets.items():
        if st.sidebar.button(name, use_container_width=True):
            st.session_state.email_input = content

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Dataset Overview")
    st.sidebar.markdown(
        """
        - **Source**: UCI SMS Spam Collection
        - **Total Messages**: 5,572
        - **Ham (Safe)**: 4,827 (86.6%)
        - **Spam (Unsafe)**: 747 (13.4%)
        - **Feature Space**: 3,000 TF-IDF features
        """
    )

    # Main Layout Tabs
    tab1, tab2, tab3 = st.tabs(["📧 Spam Classifier", "📊 Model Insights & Comparison", "⚙️ NLP Pipeline Visualizer"])

    # --- TAB 1: Classifier ---
    with tab1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📨 Input Message")
        
        email_text = st.text_area(
            "Enter or paste the email / message content to analyze:",
            value=st.session_state.email_input,
            height=180,
            placeholder="Type your message here..."
        )
        
        col_btn1, col_btn2 = st.columns([1, 6])
        with col_btn1:
            classify_clicked = st.button("Analyze & Classify", type="primary", use_container_width=True)
        with col_btn2:
            if st.button("Clear Input", use_container_width=True):
                st.session_state.email_input = ""
                st.rerun()
                
        st.markdown('</div>', unsafe_allow_html=True)

        if classify_clicked or email_text.strip() != "":
            if email_text.strip() == "":
                st.warning("Please enter some text first.")
            else:
                cleaned = clean_text(email_text)
                features = vectorizer.transform([cleaned])
                
                # Perform classification based on selection
                if selected_model_name == "Compare Both":
                    col1, col2 = st.columns(2)
                    
                    # 1. SVM Prediction
                    with col1:
                        st.markdown('<div class="card">', unsafe_allow_html=True)
                        st.markdown("#### ⚡ Linear SVM Classifier")
                        
                        svm_pred = svm_model.predict(features)[0]
                        svm_decision = svm_model.decision_function(features)[0]
                        # Map decision function to confidence (Platt scaling approximation)
                        svm_confidence = 1 / (1 + np.exp(-svm_decision))
                        
                        if svm_pred.lower() == "spam":
                            st.markdown('<div class="result-container result-spam">🚨 SPAM DETECTED</div>', unsafe_allow_html=True)
                            st.metric("Confidence Score", f"{svm_confidence * 100:.2f}%")
                        else:
                            st.markdown('<div class="result-container result-ham">✅ HAM (SAFE)</div>', unsafe_allow_html=True)
                            st.metric("Confidence Score", f"{(1 - svm_confidence) * 100:.2f}%")
                            
                        st.markdown('</div>', unsafe_allow_html=True)

                    # 2. Naive Bayes Prediction
                    with col2:
                        st.markdown('<div class="card">', unsafe_allow_html=True)
                        st.markdown("#### 📐 Multinomial Naive Bayes")
                        
                        nb_pred = nb_model.predict(features)[0]
                        nb_probs = nb_model.predict_proba(features)[0]
                        # Index 1 is spam, Index 0 is ham
                        nb_confidence = nb_probs[1] if nb_pred.lower() == "spam" else nb_probs[0]
                        
                        if nb_pred.lower() == "spam":
                            st.markdown('<div class="result-container result-spam">🚨 SPAM DETECTED</div>', unsafe_allow_html=True)
                            st.metric("Confidence Score", f"{nb_confidence * 100:.2f}%")
                        else:
                            st.markdown('<div class="result-container result-ham">✅ HAM (SAFE)</div>', unsafe_allow_html=True)
                            st.metric("Confidence Score", f"{nb_confidence * 100:.2f}%")
                            
                        st.markdown('</div>', unsafe_allow_html=True)
                
                else:
                    # Single model selected
                    model_to_use = svm_model if selected_model_name == "Linear SVM" else nb_model
                    pred = model_to_use.predict(features)[0]
                    
                    if selected_model_name == "Linear SVM":
                        decision = model_to_use.decision_function(features)[0]
                        confidence = 1 / (1 + np.exp(-decision))
                        display_conf = confidence if pred.lower() == "spam" else (1 - confidence)
                    else:
                        probs = model_to_use.predict_proba(features)[0]
                        display_conf = probs[1] if pred.lower() == "spam" else probs[0]
                    
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown(f"### 🔍 Analysis Report ({selected_model_name})")
                    
                    res_col, conf_col = st.columns([2, 1])
                    
                    with res_col:
                        if pred.lower() == "spam":
                            st.markdown('<div class="result-container result-spam" style="height:100px; font-size:1.6rem;">🚨 WARNING: CLASSIFIED AS SPAM</div>', unsafe_allow_html=True)
                        else:
                            st.markdown('<div class="result-container result-ham" style="height:100px; font-size:1.6rem;">✅ SAFE: CLASSIFIED AS HAM</div>', unsafe_allow_html=True)
                            
                    with conf_col:
                        st.metric("Model Confidence Score", f"{display_conf * 100:.2f}%")
                        st.progress(float(display_conf))
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # --- EXPLANATION & WORD HIGHLIGHTING ---
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("### 🕵️ Interactive Word-Level Attribution")
                st.markdown("Hover over highlighted words to see their classification weights. Red highlights indicate words driving the prediction towards **Spam**, while Green indicates words driving it towards **Ham**.")
                
                active_explanation_model = "Linear SVM" if selected_model_name != "Multinomial Naive Bayes" else "Multinomial Naive Bayes"
                
                # Generate highlighted text
                words_and_spaces = re.split(r'(\s+|[^\w\s\-\'])', email_text)
                html_parts = []
                word_weights = []
                
                for part in words_and_spaces:
                    if re.match(r'^[\w\-\']+$', part):
                        w_clean = clean_text(part)
                        weight = get_word_weight(w_clean, active_explanation_model)
                        
                        if weight > 0.1:
                            opacity = min(0.9, 0.2 + abs(weight)/3.0)
                            html_parts.append(
                                f'<span class="word-highlight word-spam" style="background-color: rgba(239, 68, 68, {opacity:.2f});" title="Spam weight: {weight:.4f}">{part}</span>'
                            )
                            word_weights.append((part, weight))
                        elif weight < -0.1:
                            opacity = min(0.9, 0.2 + abs(weight)/3.0)
                            html_parts.append(
                                f'<span class="word-highlight word-ham" style="background-color: rgba(16, 185, 129, {opacity:.2f});" title="Ham weight: {weight:.4f}">{part}</span>'
                            )
                            word_weights.append((part, weight))
                        else:
                            html_parts.append(part)
                    else:
                        html_parts.append(part)
                        
                highlighted_html = "".join(html_parts)
                
                # Display output in card
                st.markdown(
                    f'<div style="background-color:#F9FAFB; border-radius:10px; padding:1.25rem; border:1px solid #E5E7EB; line-height:1.75; font-size:1.1rem;">{highlighted_html}</div>', 
                    unsafe_allow_html=True
                )
                
                # Plot feature importances for words in email
                if word_weights:
                    word_weights = sorted(word_weights, key=lambda x: abs(x[1]), reverse=True)[:10]
                    words, weights = zip(*word_weights)
                    
                    fig, ax = plt.subplots(figsize=(8, 3))
                    colors = ['#EF4444' if w > 0 else '#10B981' for w in weights]
                    sns.barplot(x=list(weights), y=list(words), palette=colors, ax=ax)
                    ax.axvline(0, color='gray', linestyle='--', linewidth=0.8)
                    ax.set_title("Top Word Contributors in this Message", fontsize=10, fontweight='bold')
                    ax.set_xlabel("Feature Weight (Direction of Impact)", fontsize=8)
                    ax.tick_params(labelsize=8)
                    plt.tight_layout()
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    col_plot, col_legend = st.columns([3, 1])
                    with col_plot:
                        st.pyplot(fig)
                    with col_legend:
                        st.write("#### Legend")
                        st.markdown(
                            """
                            - **Positive (Red)**: Contributes to classifying as **Spam**.
                            - **Negative (Green)**: Contributes to classifying as **Ham**.
                            - Longer bars indicate stronger model influence.
                            """
                        )
                else:
                    st.info("No strong vocabulary keywords were found in this message to highlight.")
                    
                st.markdown('</div>', unsafe_allow_html=True)

    # --- TAB 2: Insights & Comparison ---
    with tab2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 🏆 Classifier Comparison Matrix")
        st.write("These metrics are based on evaluation of the test split (20% of the corpus):")
        
        # Metric Grid
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown('<div class="dark-card">', unsafe_allow_html=True)
            st.markdown("#### ⚡ Linear SVM Model Performance")
            
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", "98.21%")
            c2.metric("Precision", "97.08%")
            c3.metric("Recall", "89.26%")
            c4.metric("F1-Score", "93.01%")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with m_col2:
            st.markdown('<div class="dark-card">', unsafe_allow_html=True)
            st.markdown("#### 📐 Multinomial Naive Bayes Model Performance")
            
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", "97.58%")
            c2.metric("Precision", "99.19%")
            c3.metric("Recall", "82.55%")
            c4.metric("F1-Score", "90.11%")
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Comparison Table
        compare_df = pd.DataFrame({
            "Model": ["Linear SVM", "Multinomial Naive Bayes"],
            "Accuracy": [0.9821, 0.9758],
            "Precision (Spam)": [0.9708, 0.9919],
            "Recall (Spam)": [0.8926, 0.8255],
            "F1-Score": [0.9301, 0.9011]
        })
        st.dataframe(compare_df.style.format({
            "Accuracy": "{:.2%}", "Precision (Spam)": "{:.2%}",
            "Recall (Spam)": "{:.2%}", "F1-Score": "{:.2%}"
        }), use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Let's show class distribution charts dynamically if dataset exists
        df_data = load_dataset()
        if df_data is not None:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### 📊 Dataset Exploration & Length Analysis")
            
            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                st.write("#### Spam vs Ham Class Counts")
                fig1, ax1 = plt.subplots(figsize=(6, 4))
                sns.countplot(data=df_data, x="label", palette=["#10B981", "#EF4444"], ax=ax1)
                ax1.set_title("Label Counts", fontweight='bold')
                ax1.set_xlabel("Label")
                ax1.set_ylabel("Count")
                st.pyplot(fig1)
                
            with exp_col2:
                st.write("#### Message Length Distribution")
                df_data["length"] = df_data["text"].apply(len)
                fig2, ax2 = plt.subplots(figsize=(6, 4))
                # Filter down to typical length to make plot legible
                sns.histplot(data=df_data[df_data["length"] < 300], x="length", hue="label", 
                             bins=30, kde=True, palette=["#10B981", "#EF4444"], ax=ax2)
                ax2.set_title("Message Characters Length", fontweight='bold')
                ax2.set_xlabel("Length (Characters)")
                st.pyplot(fig2)
            st.markdown('</div>', unsafe_allow_html=True)

    # --- TAB 3: Preprocessing Visualizer ---
    with tab3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ Natural Language Processing (NLP) Pipeline Steps")
        st.write("Before feeding text to the machine learning model, it goes through several text preprocessing stages to reduce noise and normalize inputs:")
        
        demo_text = st.text_input("Test Preprocessing on a Custom Sentence:", "Winner!! Get $1,000 credit now. Call 0800-29388 for instructions.")
        
        # Step 1: Lowercase
        step1 = demo_text.lower()
        # Step 2: Remove punctuation
        step2 = re.sub(f"[{string.punctuation}]", " ", step1)
        # Step 3: Remove numbers
        step3 = re.sub(r"\d+", " ", step2)
        # Step 4: Tokenize & Stopwords & Lemmatize
        tokens_raw = step3.split()
        if USE_NLTK:
            tokens_stopped = [w for w in tokens_raw if w not in STOPWORDS]
            tokens_lemmed = [lemmatizer.lemmatize(w) for w in tokens_stopped]
            stop_display = f"Removed NLTK English Stopwords (Active: {len(STOPWORDS)} stopwords)"
        else:
            tokens_stopped = [w for w in tokens_raw if w not in STOPWORDS]
            tokens_lemmed = tokens_stopped
            stop_display = "Removed Fallback Stopwords (Active: 120 stopwords)"
            
        # Display Pipeline stages
        st.markdown(f"#### 1. Input Text")
        st.info(demo_text)
        
        st.markdown(f"#### 2. Lowercased Text")
        st.code(step1)
        
        st.markdown(f"#### 3. Punctuation & Digit Removal")
        st.code(step3)
        
        st.markdown(f"#### 4. Stopword Filtering")
        st.write(f"*{stop_display}*")
        st.code(f"Tokens remaining: {tokens_stopped}")
        
        st.markdown(f"#### 5. Lemmatization (Root Reduction)")
        st.write("*Reducing words to their base form (e.g. 'instructions' -> 'instruction', 'running' -> 'run')*")
        st.code(f"Final Tokens: {tokens_lemmed}")
        
        st.markdown(f"#### 6. TF-IDF Representation")
        st.write("*Fitted vocabulary checks if these terms match any of the 3,000 features. The frequency score is weighted against how common the word is in the entire dataset.*")
        
        # Show actual TF-IDF matching features if any
        if tokens_lemmed and vectorizer is not None:
            matched = []
            for t in tokens_lemmed:
                if t in vectorizer.vocabulary_:
                    matched.append(f"{t} (Vocabulary ID: {vectorizer.vocabulary_[t]})")
            if matched:
                st.success(f"Matched Vocabulary Features: {', '.join(matched)}")
            else:
                st.warning("No vocabulary features matched in this sentence.")
                
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>Task 1: Spam Email Detection | OutriX AI Internship Portfolio Project</p>", unsafe_allow_html=True)
