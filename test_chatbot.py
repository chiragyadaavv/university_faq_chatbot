import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """Preprocess text: tokenize, remove stopwords, and lemmatize"""
    text = text.lower()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    processed_tokens = [lemmatizer.lemmatize(token) for token in tokens if token.isalnum() and token not in stop_words]
    return ' '.join(processed_tokens)

def load_faq_dataset(csv_path):
    """Load FAQ dataset from CSV"""
    df = pd.read_csv(csv_path)
    return df

def build_chatbot(faq_df):
    """Build chatbot with TF-IDF vectorization"""
    faq_df['processed_question'] = faq_df['Question'].apply(preprocess_text)
    vectorizer = TfidfVectorizer()
    question_vectors = vectorizer.fit_transform(faq_df['processed_question'])
    return vectorizer, question_vectors, faq_df

def get_answer(user_query, vectorizer, question_vectors, faq_df):
    """Find the best matching answer for user query"""
    processed_query = preprocess_text(user_query)
    query_vector = vectorizer.transform([processed_query])
    similarities = cosine_similarity(query_vector, question_vectors)[0]
    best_match_idx = np.argmax(similarities)
    best_match_score = similarities[best_match_idx]
    
    if best_match_score < 0.1:
        return "I'm sorry, I couldn't find a relevant answer to your question. Please rephrase or contact the admissions office.", 0
    
    return faq_df.iloc[best_match_idx]['Answer'], best_match_score

# Load and build chatbot
faq_df = load_faq_dataset('faq_dataset.csv')
vectorizer, question_vectors, faq_df = build_chatbot(faq_df)

# Test queries
test_queries = [
    "What is the admission fee?",
    "How much does hostel cost?",
    "When do exams start?",
    "Tell me about the library",
    "xyz random gibberish",
    "How can I apply for scholarship?"
]

print("=" * 70)
print("CHATBOT TEST RESULTS")
print("=" * 70)

for query in test_queries:
    answer, confidence = get_answer(query, vectorizer, question_vectors, faq_df)
    print(f"\nQuery: {query}")
    print(f"Answer: {answer}")
    print(f"Confidence: {confidence:.2%}")
    print("-" * 70)
