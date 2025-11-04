"""GloPart-AI Streamlit app (simple prototype)

Run with:
    streamlit run main.py

The app loads the sample dataset, builds a TF-IDF vectorizer, and allows the user
to paste a new project description and find partner organisations ranked by
cosine similarity. Explanations show shared keywords that influenced the match.
"""
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px

import model_utils as mu


@st.cache_data
def load_and_prepare(csv_path: str):
    df = mu.load_data(csv_path)
    # Preprocess the combined text for TF-IDF
    df['clean_text'] = df['combined_text'].fillna('').apply(mu.preprocess_text)
    vectorizer, tfidf_matrix = mu.build_vectorizer(df['clean_text'].tolist())
    return df, vectorizer, tfidf_matrix


def main():
    st.title('GloPart-AI — Global Partnership Assistant (Prototype)')
    st.markdown('Explainable partner recommender for SDG-aligned projects (TF-IDF + Cosine)')

    # Determine data path relative to this file
    csv_path = Path(__file__).parent / 'data' / 'projects.csv'
    df, vectorizer, tfidf_matrix = load_and_prepare(str(csv_path))

    # Sidebar filters
    st.sidebar.header('Filters')
    region = st.sidebar.selectbox('Region', ['Any', 'Africa', 'Asia', 'Americas', 'Europe'])
    sectors = ['Any'] + sorted(df['Sector'].dropna().unique().tolist())
    sector = st.sidebar.selectbox('Sector', sectors)
    funding_types = ['Any'] + sorted(df['Funding_Type'].dropna().unique().tolist())
    funding = st.sidebar.selectbox('Funding Type', funding_types)

    st.subheader('Enter a new project description')
    input_title = st.text_input('Project Title (optional)', '')
    input_desc = st.text_area('Project Description', height=200)
    top_k = st.slider('Number of partners to return', 1, 10, 5)
    diversity = st.checkbox('Enforce diversity rule', value=True)
    diversity_method = st.selectbox('Diversity method', ['mmr', 'country_cap', 'none'])
    lambda_param = 0.7
    country_penalty_weight = 0.3
    max_per_country = 2
    if diversity_method == 'mmr':
        lambda_param = st.slider('MMR lambda (relevance vs diversity)', 0.0, 1.0, 0.7)
        country_penalty_weight = st.slider('Country penalty weight', 0.0, 1.0, 0.3)
        sector_penalty_weight = st.slider('Sector penalty weight', 0.0, 1.0, 0.0)
    elif diversity_method == 'country_cap':
        max_per_country = st.slider('Max partners per country', 1, 5, 2)

    if st.button('Find Partners'):
        if not input_desc.strip():
            st.warning('Please provide a project description to search for partners.')
        else:
            query = (input_title + ' ' + input_desc).strip()
            results = mu.find_similar(df,
                                     input_text=query,
                                     vectorizer=vectorizer,
                                     tfidf_matrix=tfidf_matrix,
                                     top_k=top_k,
                                     region=region,
                                     sector=sector,
                                     funding_type=funding,
                                     diversity=diversity,
                                     diversity_method=diversity_method,
                                     lambda_param=lambda_param,
                                     country_penalty_weight=country_penalty_weight,
                                     sector_penalty_weight=sector_penalty_weight,
                                     max_per_country=max_per_country)

            if not results:
                st.info('No matching partners found with current filters.')
            else:
                # Display results table
                out_df = pd.DataFrame(results)
                out_df_display = out_df[['Partner_Name','Country','Sector','Funding_Type','Score','Explanation']]
                out_df_display['Score'] = out_df_display['Score'].round(3)
                st.subheader('Recommended Partners')
                st.table(out_df_display)

                # Plot an interactive bar chart with Plotly
                fig = px.bar(out_df.sort_values('Score', ascending=True),
                             x='Score', y='Partner_Name', orientation='h',
                             color='Score', range_x=[0,1], labels={'Score':'Similarity'})
                fig.update_layout(title='Partner similarity', height=350, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                # Show small evaluation metric (Precision@K with simple threshold)
                p_at_k = mu.evaluate_precision_at_k(results, k=top_k, threshold=0.25)
                st.markdown(f'**Simulated Precision@{top_k}:** {p_at_k:.2f} (threshold=0.25)')

                # Show contact and website details below the table for each partner
                st.markdown('---')
                st.subheader('Partner contact & capacity')
                for r in results:
                    st.markdown(f"**{r['Partner_Name']}** — {r.get('Country','')} — {r.get('Sector','')}")
                    if r.get('Website'):
                        st.markdown(f"Website: <{r.get('Website')}>", unsafe_allow_html=True)
                    if r.get('Contact'):
                        st.markdown(f"Contact: {r.get('Contact')}")
                    if r.get('Capacity_Areas'):
                        st.markdown(f"Capacity areas: {r.get('Capacity_Areas')}")
                    st.markdown('')


if __name__ == '__main__':
    main()
