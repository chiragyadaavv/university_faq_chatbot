import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from googletrans import Translator

# Initialize
lemmatizer = WordNetLemmatizer()
translator = Translator()

def preprocess_text(text):
    """Preprocess text"""
    text = text.lower()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    processed_tokens = [lemmatizer.lemmatize(token) for token in tokens if token.isalnum() and token not in stop_words]
    return ' '.join(processed_tokens)

def load_faq_dataset(csv_path):
    """Load FAQ dataset"""
    df = pd.read_csv(csv_path)
    return df

def build_multilang_chatbot(faq_df):
    """Build multilingual chatbot"""
    model = SentenceTransformer('all-MiniLM-L6-v2')
    faq_df['processed_question'] = faq_df['Question'].apply(preprocess_text)
    question_embeddings = model.encode(faq_df['processed_question'].tolist(), convert_to_tensor=False)
    return model, question_embeddings, faq_df

def get_answer_multilang(user_query, model, question_embeddings, faq_df, language='en'):
    """Get answer with language support"""
    try:
        # Detect and translate if needed
        detected_lang = translator.detect(user_query).lang
        
        if detected_lang != 'en':
            translated_query = translator.translate(user_query, src_lang=detected_lang, dest_lang='en')['text']
        else:
            translated_query = user_query
        
        # Preprocess
        processed_query = preprocess_text(translated_query)
        
        # Get embeddings
        query_embedding = model.encode(processed_query, convert_to_tensor=False)
        
        # Find best match
        similarities = cosine_similarity([query_embedding], question_embeddings)[0]
        best_match_idx = np.argmax(similarities)
        best_match_score = similarities[best_match_idx]
        
        if best_match_score < 0.3:
            base_answer = "I'm sorry, I couldn't find a relevant answer to your question. Please rephrase or contact the admissions office."
        else:
            base_answer = faq_df.iloc[best_match_idx]['Answer']
        
        # Translate answer back if needed
        if language != 'en':
            answer_text = translator.translate(base_answer, src_lang='en', dest_lang=language)['text']
        else:
            answer_text = base_answer
        
        return answer_text, best_match_score
    
    except Exception as e:
        return f"Error processing query: {str(e)}", 0

def main():
    """Main multilingual chatbot"""
    print("=" * 70)
    print("Welcome to University FAQ Chatbot (Multilingual Edition)")
    print("Supported languages: English (en), Hindi (hi)")
    print("=" * 70)
    
    print("\nLoading BERT model (this may take a moment)...")
    faq_df = load_faq_dataset('faq_dataset.csv')
    model, question_embeddings, faq_df = build_multilang_chatbot(faq_df)
    
    print("Chatbot initialized successfully!")
    print("Type 'exit' to quit.\n")
    
    current_language = 'en'
    
    while True:
        print(f"Current language: {current_language} (change with 'lang en' or 'lang hi')")
        user_input = input("You: ").strip()
        
        if user_input.lower() == 'exit':
            print("Thank you for using University FAQ Chatbot. Goodbye!")
            break
        
        if user_input.lower().startswith('lang '):
            lang_code = user_input.split()[1].lower()
            if lang_code in ['en', 'hi']:
                current_language = lang_code
                print(f"Language changed to: {lang_code}\n")
            else:
                print("Supported languages: 'en' (English), 'hi' (Hindi)\n")
            continue
        
        if not user_input:
            print("Please enter a valid question.\n")
            continue
        
        answer, confidence = get_answer_multilang(user_input, model, question_embeddings, faq_df, current_language)
        print(f"Chatbot: {answer}")
        print(f"(Confidence: {confidence:.2%})\n")

if __name__ == "__main__":
    main()
