import pytest
from pathlib import Path
import model_utils as mu


DATA_PATH = Path(__file__).parent.parent / 'data' / 'projects.csv'


def test_load_data():
    df = mu.load_data(str(DATA_PATH))
    assert not df.empty
    assert 'combined_text' in df.columns


def test_preprocess_and_vectorizer():
    df = mu.load_data(str(DATA_PATH))
    sample = df['combined_text'].iloc[0]
    cleaned = mu.preprocess_text(sample)
    assert isinstance(cleaned, str)
    # Build vectorizer
    corpus = df['combined_text'].fillna('').apply(mu.preprocess_text).tolist()
    vec, mat = mu.build_vectorizer(corpus, max_features=1000)
    assert mat.shape[0] == len(corpus)


def test_find_similar_basic():
    df = mu.load_data(str(DATA_PATH))
    df['clean_text'] = df['combined_text'].fillna('').apply(mu.preprocess_text)
    vec, mat = mu.build_vectorizer(df['clean_text'].tolist())
    query = 'Climate smart irrigation with IoT soil moisture sensors and farmer advisory'
    results = mu.find_similar(df, input_text=query, vectorizer=vec, tfidf_matrix=mat, top_k=3)
    assert isinstance(results, list)
    if results:
        r = results[0]
        assert 'Partner_Name' in r
        assert 'Score' in r
        assert 'Explanation' in r


def test_mmr_diversity_effect():
    # Ensure that with a high country_penalty_weight, selections prefer different countries
    df = mu.load_data(str(DATA_PATH))
    df['clean_text'] = df['combined_text'].fillna('').apply(mu.preprocess_text)
    vec, mat = mu.build_vectorizer(df['clean_text'].tolist())
    query = 'soil moisture sensors irrigation farmers'
    res_low_penalty = mu.find_similar(df, input_text=query, vectorizer=vec, tfidf_matrix=mat,
                                      top_k=4, diversity=True, diversity_method='mmr',
                                      lambda_param=0.7, country_penalty_weight=0.0)
    res_high_penalty = mu.find_similar(df, input_text=query, vectorizer=vec, tfidf_matrix=mat,
                                       top_k=4, diversity=True, diversity_method='mmr',
                                       lambda_param=0.7, country_penalty_weight=0.9)
    # Count countries selected
    countries_low = [r['Country'] for r in res_low_penalty]
    countries_high = [r['Country'] for r in res_high_penalty]
    # With high penalty, expect more unique countries (or at least not fewer)
    assert len(set(countries_high)) >= len(set(countries_low))


def test_mmr_sector_diversity_effect():
    df = mu.load_data(str(DATA_PATH))
    df['clean_text'] = df['combined_text'].fillna('').apply(mu.preprocess_text)
    vec, mat = mu.build_vectorizer(df['clean_text'].tolist())
    query = 'soil moisture sensors irrigation farmers'
    res_no_sector_pen = mu.find_similar(df, input_text=query, vectorizer=vec, tfidf_matrix=mat,
                                        top_k=5, diversity=True, diversity_method='mmr',
                                        lambda_param=0.7, country_penalty_weight=0.1, sector_penalty_weight=0.0)
    res_with_sector_pen = mu.find_similar(df, input_text=query, vectorizer=vec, tfidf_matrix=mat,
                                          top_k=5, diversity=True, diversity_method='mmr',
                                          lambda_param=0.7, country_penalty_weight=0.1, sector_penalty_weight=0.9)
    sectors_no = [r['Sector'] for r in res_no_sector_pen]
    sectors_yes = [r['Sector'] for r in res_with_sector_pen]
    assert len(set(sectors_yes)) >= len(set(sectors_no))
