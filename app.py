import pandas as pd
import streamlit as st
from groq import Groq

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Brightcart Weekly Sales",
    layout="wide"
)

st.title("Brightcart Weekly Sales Dashboard")


# ==================================================
# 2. LOAD AND CLEAN DATA
# ==================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "clean_Data.csv",
        parse_dates=["date"]
    )

    # Validate required columns
    required_columns = ["date", "store", "sales", "category"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # FIX 1: Convert sales values to numeric
    df["sales"] = (
        df["sales"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["sales"] = pd.to_numeric(
        df["sales"],
        errors="coerce"
    )

    # Remove rows with invalid sales or dates
    df = df.dropna(
        subset=["sales", "date"]
    ).copy()

    # Clean store and category names
    df["store"] = df["store"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    # FIX 2: Calculate Monday of each week
    df["week"] = (
        df["date"]
        - pd.to_timedelta(
            df["date"].dt.weekday,
            unit="D"
        )
    )

    return df


try:

    df = load_data()

except Exception as error:

    st.error(f"Dataset Error: {error}")
    st.stop()


# ==================================================
# 3. SIDEBAR STORE FILTER
# ==================================================

st.sidebar.header("Dashboard Filters")

available_stores = sorted(
    df["store"].dropna().unique().tolist()
)

selected_stores = st.sidebar.multiselect(
    "Select Stores",
    options=available_stores,
    default=available_stores
)

filtered_df = df[
    df["store"].isin(selected_stores)
].copy()


# ==================================================
# 4. TOTAL SALES
# ==================================================

total_sales = filtered_df["sales"].sum()

st.metric(
    label="Total Sales",
    value=f"{total_sales:,.2f}"
)


# ==================================================
# 5. WEEKLY SALES BY STORE
# ==================================================

st.subheader("Weekly Sales by Store")

weekly = (
    filtered_df.groupby(
        ["week", "store"]
    )["sales"]
    .sum()
    .reset_index()
)

if not weekly.empty:

    weekly_pivot = weekly.pivot(
        index="week",
        columns="store",
        values="sales"
    )

    st.line_chart(weekly_pivot)

else:

    st.info(
        "No sales data available for selected stores."
    )


# ==================================================
# 6. TOP CATEGORIES
# ==================================================

st.subheader("Top Categories")

top_categories = (
    filtered_df.groupby("category")["sales"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

st.dataframe(
    top_categories,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# 7. AI SALES ASSISTANT
# ==================================================

st.divider()

st.subheader("Ask a Question About Your Sales")

question = st.text_input(
    "Example: Which store sold the most in the week of Oct 12?"
)

if question.strip():

    if filtered_df.empty:

        st.warning(
            "No sales data available. Please select a store."
        )

    else:

        # ==========================================
        # 8. DIRECT AIRPORT SALES CALCULATION
        # ==========================================

        if "airport" in question.lower():

            airport_data = filtered_df[
                filtered_df["store"]
                .str.contains(
                    "airport",
                    case=False,
                    na=False
                )
            ]

            if not airport_data.empty:

                airport_sales = airport_data["sales"].sum()

                st.success("Airport Sales Analysis")

                st.metric(
                    "Total Sales at Airport",
                    f"{airport_sales:,.2f}"
                )

            else:

                st.warning(
                    "No Airport sales found in selected stores."
                )

        # ==========================================
        # 9. GROQ AI ANALYSIS
        # ==========================================

        data_summary = (
            filtered_df.groupby(
                ["week", "store", "category"]
            )["sales"]
            .sum()
            .reset_index()
            .to_csv(index=False)
        )

        try:

            # Check API key
            if "GROQ_API_KEY" not in st.secrets:

                st.error(
                    "Groq API key missing. "
                    "Check .streamlit/secrets.toml"
                )

                st.stop()

            # Initialize Groq
            client = Groq(
                api_key=st.secrets["GROQ_API_KEY"]
            )

            with st.spinner("Analyzing sales data..."):

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a sales analyst for Brightcart. "
                                "Answer questions only using the provided "
                                "sales data. "
                                "If information is unavailable, say "
                                "you don't have that information. "
                                "Keep answers short and accurate."
                            )
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Sales Data (CSV):\n"
                                f"{data_summary}\n\n"
                                f"Question: {question}"
                            )
                        }
                    ],
                    max_completion_tokens=4096,
                    reasoning_effort="low"
                )

            # ==========================================
            # 10. FIX EMPTY AI RESPONSE
            # ==========================================

            answer = response.choices[0].message.content

            if answer and answer.strip():

                st.success("AI Analysis Complete")

                st.markdown("### AI Sales Analysis")

                st.write(answer)

            else:

                st.warning(
                    "AI request completed, but no text answer was returned."
                )

                st.write(
                    "Finish Reason:",
                    response.choices[0].finish_reason
                )

                with st.expander("Debug API Response"):

                    st.json(response.model_dump())

        except Exception as error:

            st.error(
                f"AI Assistant Error: {error}"
            )

            st.exception(error)
