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
    # Convert to lowercase
    text = text.lower()
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords and lemmatize
    stop_words = set(stopwords.words('english'))
    processed_tokens = [lemmatizer.lemmatize(token) for token in tokens if token.isalnum() and token not in stop_words]
    
    # Join back to string
    return ' '.join(processed_tokens)

def load_faq_dataset(csv_path):
    """Load FAQ dataset from CSV"""
    df = pd.read_csv(csv_path)
    return df

def build_chatbot(faq_df):
    """Build chatbot with TF-IDF vectorization"""
    # Preprocess all questions in the dataset
    faq_df['processed_question'] = faq_df['Question'].apply(preprocess_text)
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer()
    
    # Fit and transform the questions
    question_vectors = vectorizer.fit_transform(faq_df['processed_question'])
    
    return vectorizer, question_vectors, faq_df

def get_answer(user_query, vectorizer, question_vectors, faq_df):
    """Find the best matching answer for user query"""
    # Preprocess user query
    processed_query = preprocess_text(user_query)
    
    # Vectorize user query
    query_vector = vectorizer.transform([processed_query])
    
    # Calculate cosine similarity with all questions
    similarities = cosine_similarity(query_vector, question_vectors)[0]
    
    # Find the index of the best match
    best_match_idx = np.argmax(similarities)
    best_match_score = similarities[best_match_idx]
    
    # If similarity is too low, return a default message
    if best_match_score < 0.1:
        return "I'm sorry, I couldn't find a relevant answer to your question. Please rephrase or contact the admissions office.", 0
    
    return faq_df.iloc[best_match_idx]['Answer'], best_match_score

def main():
    """Main chatbot function"""
    print("=" * 60)
    print("Welcome to University FAQ Chatbot")
    print("=" * 60)
    
    # Load and build chatbot
    faq_df = load_faq_dataset('faq_dataset.csv')
    vectorizer, question_vectors, faq_df = build_chatbot(faq_df)
    
    print("\nChatbot initialized successfully!")
    print("Type 'exit' to quit the chatbot.\n")
    
    # Chat loop
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() == 'exit':
            print("Thank you for using University FAQ Chatbot. Goodbye!")
            break
        
        if not user_input:
            print("Please enter a valid question.\n")
            continue
        
        answer_text, confidence = get_answer(user_input, vectorizer, question_vectors, faq_df)
        print(f"Chatbot: {answer_text}")
        print(f"(Confidence: {confidence:.2%})\n")

if __name__ == "__main__":
    main()
