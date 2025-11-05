from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

# Initialize
lemmatizer = WordNetLemmatizer()
model = None
question_embeddings = None
faq_df = None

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

def build_chatbot(faq_df):
    """Build chatbot with BERT"""
    bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    faq_df['processed_question'] = faq_df['Question'].apply(preprocess_text)
    q_embeddings = bert_model.encode(faq_df['processed_question'].tolist(), convert_to_tensor=False)
    return bert_model, q_embeddings, faq_df

def get_answer(user_query):
    """Get answer from chatbot"""
    processed_query = preprocess_text(user_query)
    query_embedding = model.encode(processed_query, convert_to_tensor=False)
    similarities = cosine_similarity([query_embedding], question_embeddings)[0]
    best_match_idx = np.argmax(similarities)
    best_match_score = similarities[best_match_idx]
    
    if best_match_score < 0.3:
        answer = "I'm sorry, I couldn't find a relevant answer. Please contact the admissions office."
        confidence = 0
    else:
        answer = faq_df.iloc[best_match_idx]['Answer']
        confidence = best_match_score
    
    return answer, confidence

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """Chat API endpoint"""
    data = request.json
    user_message = data.get('message', '').strip()
    
    if not user_message:
        return jsonify({'error': 'Empty message'}), 400
    
    answer, confidence = get_answer(user_message)
    
    return jsonify({
        'question': user_message,
        'answer': answer,
        'confidence': f"{confidence:.2%}"
    })

@app.route('/api/faq', methods=['GET'])
def get_faq():
    """Get all FAQ entries"""
    faq_list = faq_df[['Question', 'Answer']].to_dict('records')
    return jsonify(faq_list)

if __name__ == '__main__':
    print("Loading chatbot...")
    faq_df = load_faq_dataset('faq_dataset.csv')
    model, question_embeddings, faq_df = build_chatbot(faq_df)
    print("Chatbot loaded! Starting Flask app...")
    app.run(debug=True, port=5000)
