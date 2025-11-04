"""model_utils.py

Utility functions for the GloPart-AI prototype.

Features:
- Load dataset
- Text preprocessing (cleaning, tokenization, lemmatization)
- TF-IDF vectorizer build and vectorization
- Cosine-similarity ranking and fairness filter
- Explanation generator (shared keywords)
"""
from typing import List, Dict, Optional, Tuple
import re
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import spacy
except Exception:
    spacy = None

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
except Exception:
    nltk = None


def ensure_nltk():
    """Attempt to import/download minimal NLTK resources if available."""
    global nltk
    if nltk is None:
        try:
            import nltk as _n
            nltk = _n
        except Exception:
            return False
    try:
        stopwords.words('english')
        _ = WordNetLemmatizer()
    except Exception:
        # Try to download resources (will require internet the first time)
        try:
            nltk.download('punkt')
            nltk.download('stopwords')
            nltk.download('wordnet')
            nltk.download('omw-1.4')
        except Exception:
            return False
    return True


def ensure_spacy(model_name: str = 'en_core_web_sm') -> Optional[object]:
    """Try to load spaCy model. Returns the nlp object or None."""
    global spacy
    if spacy is None:
        try:
            import spacy as _s
            spacy = _s
        except Exception:
            return None
    try:
        return spacy.load(model_name)
    except Exception:
        # If model not installed, try to load by package name fallback
        try:
            return spacy.load('en')
        except Exception:
            return None


def load_data(csv_path: str) -> pd.DataFrame:
    p = Path(csv_path)
    df = pd.read_csv(p)
    # Ensure expected columns exist
    expected = ['Partner_Name', 'Project_Title', 'Description', 'Country', 'Sector', 'Funding_Type', 'Keywords']
    for col in expected:
        if col not in df.columns:
            df[col] = ''
    # Create a combined text field for matching
    df['combined_text'] = (df['Project_Title'].fillna('') + ' ' + df['Description'].fillna('') + ' ' + df['Keywords'].fillna(''))
    return df


def preprocess_text(text: str) -> str:
    """Simple preprocessing: lowercase, remove punctuation, remove stopwords, lemmatize tokens.

    Returns a cleaned string suitable for TF-IDF.
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    # remove URLs and emails
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    # replace punctuation with spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()

    # Prefer spaCy for tokenization and lemmatization if available
    nlp = ensure_spacy()
    if nlp is not None:
        doc = nlp(text)
        tokens_out = []
        for token in doc:
            if token.is_stop or token.is_punct or token.is_space:
                continue
            lemma = token.lemma_.lower().strip()
            if lemma:
                tokens_out.append(lemma)
        # include named entities and noun chunks as additional tokens (phrase detection)
        for ent in doc.ents:
            ent_text = '_'.join(ent.text.lower().split())
            tokens_out.append(ent_text)
        return ' '.join(tokens_out)

    # Stopwords and lemmatizer fallback to NLTK
    stop_words = set()
    lemmatizer = None
    if ensure_nltk():
        from nltk.corpus import stopwords as _sw
        from nltk.stem import WordNetLemmatizer as _L
        stop_words = set(_sw.words('english'))
        lemmatizer = _L()
    else:
        # Minimal fallback stop words
        stop_words = set(['the','and','of','to','in','for','a','an','on','with','by','is','that'])
    cleaned = []
    for t in tokens:
        if t in stop_words:
            continue
        if lemmatizer:
            t = lemmatizer.lemmatize(t)
        cleaned.append(t)
    return ' '.join(cleaned)


def build_vectorizer(corpus: List[str], max_features: int = 5000) -> Tuple[TfidfVectorizer, np.ndarray]:
    """Build TF-IDF vectorizer (unigrams + bigrams) and return fitted vectorizer and matrix."""
    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=max_features)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, tfidf_matrix


def get_top_n_terms(vector, feature_names, n=10):
    # vector: 1D sparse vector
    if hasattr(vector, 'toarray'):
        vec = vector.toarray().ravel()
    else:
        vec = np.array(vector).ravel()
    top_idx = np.argsort(vec)[::-1][:n]
    terms = [(feature_names[i], float(vec[i])) for i in top_idx if vec[i] > 0]
    return terms


def find_similar(df: pd.DataFrame,
                 input_text: str,
                 vectorizer: TfidfVectorizer,
                 tfidf_matrix,
                 top_k: int = 5,
                 region: Optional[str] = None,
                 sector: Optional[str] = None,
                 funding_type: Optional[str] = None,
                 diversity: bool = True,
                 diversity_method: str = 'mmr',
                 lambda_param: float = 0.7,
                 country_penalty_weight: float = 0.3,
                 sector_penalty_weight: float = 0.0,
                 max_per_country: int = 2) -> List[Dict]:
    """Find top_k similar partner projects to the input_text.

    Filters: region (string), sector, funding_type. Region mapping is basic and based on country.
    Diversity: apply a simple fairness rule to avoid all results from same country.
    """
    # Apply filters
    filtered = df.copy()
    if sector and sector.lower() != 'any':
        filtered = filtered[filtered['Sector'].str.lower() == sector.lower()]
    if funding_type and funding_type.lower() != 'any':
        filtered = filtered[filtered['Funding_Type'].str.lower() == funding_type.lower()]
    if region and region.lower() != 'any':
        # Very small region mapping for sample countries
        region_map = {
            'africa': ['kenya','ethiopia','uganda'],
            'asia': ['india','philippines','nepal'],
            'americas': ['mexico','brazil'],
            'europe': []
        }
        allowed = region_map.get(region.lower(), [])
        if allowed:
            filtered = filtered[filtered['Country'].str.lower().isin(allowed)]

    if filtered.empty:
        return []

    # Preprocess input and vectorize
    clean_input = preprocess_text(input_text)
    input_vec = vectorizer.transform([clean_input])

    sims = cosine_similarity(input_vec, tfidf_matrix[filtered.index]).ravel()

    # Attach scores
    results_df = filtered.copy()
    results_df['score'] = sims

    # Sort by score
    results_df = results_df.sort_values('score', ascending=False)

    # Re-ranking / diversity strategies
    if diversity and diversity_method == 'country_cap':
        selected = []
        country_counts = {}
        for idx, row in results_df.iterrows():
            country = str(row['Country']) if pd.notna(row['Country']) else 'Unknown'
            cnt = country_counts.get(country, 0)
            if cnt >= max_per_country:
                continue
            selected.append((idx, row))
            country_counts[country] = cnt + 1
            if len(selected) >= top_k:
                break
        # Fill if needed
        if len(selected) < top_k:
            for idx, row in results_df.iterrows():
                if any(idx == sidx for sidx, _ in selected):
                    continue
                selected.append((idx, row))
                if len(selected) >= top_k:
                    break

    elif diversity and diversity_method == 'mmr':
        # Use Maximal Marginal Relevance (MMR) with an additional country-penalty term
        # Candidates in the order of descending similarity
        cand_indices = results_df.index.tolist()
        cand_sims = results_df['score'].values

        # Build a matrix of similarities between candidate documents
        cand_matrix = tfidf_matrix[cand_indices]
        if len(cand_indices) == 0:
            return []
        pair_sim = cosine_similarity(cand_matrix)

        # Map index -> pos
        idx_to_pos = {idx: pos for pos, idx in enumerate(cand_indices)}

        selected_pos = []
        country_counts = {}

        while len(selected_pos) < min(top_k, len(cand_indices)):
            best_score = None
            best_pos = None
            for pos, idx in enumerate(cand_indices):
                if pos in selected_pos:
                    continue
                sim_to_query = float(cand_sims[pos])
                if not selected_pos:
                    redundancy = 0.0
                else:
                    redundancy = max(float(pair_sim[pos, s]) for s in selected_pos)
                # attribute penalties: country and sector (extendable)
                country = str(results_df.loc[idx, 'Country']) if pd.notna(results_df.loc[idx, 'Country']) else 'Unknown'
                cnt_country = country_counts.get(('Country', country), 0)
                country_pen = country_penalty_weight * (cnt_country / (1 + cnt_country))
                sector = str(results_df.loc[idx, 'Sector']) if pd.notna(results_df.loc[idx, 'Sector']) else 'Unknown'
                cnt_sector = country_counts.get(('Sector', sector), 0)
                sector_pen = sector_penalty_weight * (cnt_sector / (1 + cnt_sector))
                penalty = country_pen + sector_pen
                score = lambda_param * sim_to_query - (1.0 - lambda_param) * redundancy - penalty
                if (best_score is None) or (score > best_score):
                    best_score = score
                    best_pos = pos
            if best_pos is None:
                break
            selected_pos.append(best_pos)
            # update country count
            sel_idx = cand_indices[best_pos]
            sel_country = str(results_df.loc[sel_idx, 'Country']) if pd.notna(results_df.loc[sel_idx, 'Country']) else 'Unknown'
            sel_sector = str(results_df.loc[sel_idx, 'Sector']) if pd.notna(results_df.loc[sel_idx, 'Sector']) else 'Unknown'
            country_counts[('Country', sel_country)] = country_counts.get(('Country', sel_country), 0) + 1
            country_counts[('Sector', sel_sector)] = country_counts.get(('Sector', sel_sector), 0) + 1

        selected = [(cand_indices[pos], results_df.loc[cand_indices[pos]]) for pos in selected_pos]

    else:
        # No special diversity: simple top-k
        selected = list(results_df.head(top_k).iterrows())

    feature_names = vectorizer.get_feature_names_out()
    input_top_terms = [t for t,_ in get_top_n_terms(input_vec, feature_names, n=30)]

    # Also extract entities from the input if spaCy available
    nlp = ensure_spacy()
    input_entities = []
    if nlp is not None:
        doc = nlp(input_text)
        input_entities = ['_'.join(ent.text.lower().split()) for ent in doc.ents]

    out = []
    for idx, row in selected[:top_k]:
        doc_vec = tfidf_matrix[idx]
        doc_top_terms = [t for t,_ in get_top_n_terms(doc_vec, feature_names, n=30)]
        shared = [t for t in input_top_terms if t in doc_top_terms]
        explanation = ', '.join(shared[:8]) if shared else ', '.join(doc_top_terms[:5])
        out.append({
            'Partner_Name': row['Partner_Name'],
            'Project_Title': row.get('Project_Title', ''),
            'Country': row.get('Country', ''),
            'Sector': row.get('Sector', ''),
            'Funding_Type': row.get('Funding_Type', ''),
            'Contact': row.get('Contact', ''),
            'Website': row.get('Website', ''),
            'Capacity_Areas': row.get('Capacity_Areas', ''),
            'Score': float(row['score']),
            'Explanation': explanation
        })
    return out


def evaluate_precision_at_k(results: List[Dict], k: int = 5, threshold: float = 0.2) -> float:
    """A simplistic Precision@K: treat items with Score >= threshold as relevant.
    Returns fraction of the top-k results considered relevant.
    """
    if not results:
        return 0.0
    topk = results[:k]
    relevant = sum(1 for r in topk if r['Score'] >= threshold)
    return relevant / min(k, len(results))
