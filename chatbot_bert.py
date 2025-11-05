import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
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

def build_bert_chatbot(faq_df):
    """Build chatbot with BERT embeddings for better semantic understanding"""
    # Load pre-trained BERT model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Preprocess all questions
    faq_df['processed_question'] = faq_df['Question'].apply(preprocess_text)
    
    # Generate BERT embeddings for all questions
    question_embeddings = model.encode(faq_df['processed_question'].tolist(), convert_to_tensor=False)
    
    return model, question_embeddings, faq_df

def get_answer_bert(user_query, model, question_embeddings, faq_df):
    """Find the best matching answer using BERT embeddings"""
    # Preprocess user query
    processed_query = preprocess_text(user_query)
    
    # Generate BERT embedding for query
    query_embedding = model.encode(processed_query, convert_to_tensor=False)
    
    # Calculate cosine similarity
    similarities = cosine_similarity([query_embedding], question_embeddings)[0]
    
    # Find best match
    best_match_idx = np.argmax(similarities)
    best_match_score = similarities[best_match_idx]
    
    # Threshold check
    if best_match_score < 0.3:
        return "I'm sorry, I couldn't find a relevant answer to your question. Please rephrase or contact the admissions office.", 0
    
    return faq_df.iloc[best_match_idx]['Answer'], best_match_score

def main():
    """Main chatbot function with BERT"""
    print("=" * 60)
    print("Welcome to University FAQ Chatbot (BERT Edition)")
    print("Using advanced semantic understanding with BERT embeddings")
    print("=" * 60)
    
    # Load and build chatbot
    print("\nLoading BERT model (this may take a moment)...")
    faq_df = load_faq_dataset('faq_dataset.csv')
    model, question_embeddings, faq_df = build_bert_chatbot(faq_df)
    
    print("Chatbot initialized successfully!")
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
        
        answer_text, confidence = get_answer_bert(user_input, model, question_embeddings, faq_df)
        print(f"Chatbot: {answer_text}")
        print(f"(Confidence: {confidence:.2%})\n")

if __name__ == "__main__":
    main()
