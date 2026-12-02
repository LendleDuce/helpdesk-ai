
import streamlit as st
import pandas as pd

from pathlib import Path
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="centered"
)

st.title("🎧 HelpDesk AI")

st.write(
    "Welcome to HelpDesk AI! Enter a support request, "
    "and the AI will predict whether it belongs to "
    "Technology, Billing, or Account Access."
)

st.divider()


# --------------------------------------------------
# LOAD AND VALIDATE DATASET
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"


@st.cache_data
def load_data(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    required_columns = ["request", "category"]

    if not all(column in df.columns for column in required_columns):
        raise ValueError(
            "Your CSV must contain the columns "
            "'request' and 'category'."
        )

    df = df[required_columns].copy()

    # Check for missing or blank values
    for column in required_columns:
        if df[column].isna().any():
            raise ValueError(
                f"The {column} column contains missing values."
            )

        df[column] = df[column].astype(str).str.strip()

        if (df[column] == "").any():
            raise ValueError(
                f"The {column} column contains blank values."
            )

    # Check total number of requests
    if len(df) != 90:
        raise ValueError(
            f"Expected exactly 90 requests, but found {len(df)}."
        )

    # Check category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != expected_counts:
        raise ValueError(
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return df


try:
    if not DATA_PATH.exists():
        st.error(
            "Could not find tickets.csv. "
            "Please place tickets.csv in the same folder as app.py."
        )
        st.stop()

    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    df = load_data(csv_contents)

except (ValueError, pd.errors.ParserError, UnicodeError) as error:
    st.error(f"Invalid dataset: {error}")
    st.stop()


# --------------------------------------------------
# DISPLAY DATASET INFORMATION
# --------------------------------------------------

st.header("📊 Dataset Overview")

category_counts = (
    df["category"]
    .value_counts()
    .reindex(
        ["Technology", "Billing", "Account Access"],
        fill_value=0
    )
)

st.write("Your AI model is trained using 90 fictional support requests.")

st.dataframe(
    category_counts.rename("Number of Requests"),
    use_container_width=True
)

st.metric("Total Requests", len(df))


# --------------------------------------------------
# TRAIN AND EVALUATE MODEL
# --------------------------------------------------

@st.cache_data
def train_and_evaluate(csv_contents):

    data = load_data(csv_contents)

    X = data["request"]
    y = data["category"]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer()
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_and_evaluate(csv_contents)


# --------------------------------------------------
# DISPLAY MODEL PERFORMANCE
# --------------------------------------------------

st.header("🤖 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Test Accuracy",
        f"{accuracy:.1%}"
    )

with col2:
    st.metric(
        "Test Examples",
        test_examples
    )

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It does not measure confidence in an individual prediction."
)


# --------------------------------------------------
# CLASSIFY SUPPORT REQUESTS
# --------------------------------------------------

st.divider()

st.header("💬 Classify a Support Request")

st.write(
    "Describe the problem below. The AI will predict "
    "which support department should handle it."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder="Example: My computer keeps freezing whenever I open applications..."
)

if st.button(
    "🔍 Classify Request",
    use_container_width=True
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        prediction = model.predict([user_request.strip()])[0]

        st.success("Classification Complete!")

        st.subheader("Predicted Category")

        st.markdown(
            f"## 📌 {prediction}"
        )


# --------------------------------------------------
# EXAMPLE REQUESTS
# --------------------------------------------------

st.divider()

st.header("📝 Example Requests")

st.write("Try entering one of these examples into the text box:")

st.markdown("""
**Technology**
- My laptop keeps crashing when I open applications.

**Billing**
- I was charged twice for the same subscription.

**Account Access**
- I forgot my password and cannot sign in.
""")


# --------------------------------------------------
# HOW IT WORKS
# --------------------------------------------------

st.divider()

st.header("⚙️ How It Works")

st.markdown("""
1. **Dataset:** The app loads 90 fictional support requests from tickets.csv.

2. **Data Splitting:** The dataset is divided into 80% training data and 20% testing data.

3. **TF-IDF:** Converts written support requests into numerical features that the AI can understand.

4. **Logistic Regression:** Learns patterns from the training requests to predict a support category.

5. **Prediction:** When you enter a new request, the trained model predicts Technology, Billing, or Account Access.
""")

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)
