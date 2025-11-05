# University FAQ Chatbot

## Project Overview
A retrieval-based FAQ chatbot that answers student queries about university information using Natural Language Processing and machine learning techniques.

## Features
- **Text Preprocessing**: Tokenization, stopword removal, and lemmatization using NLTK [web:10]
- **TF-IDF Vectorization**: Converts questions into numerical vectors for similarity matching [web:2]
- **Cosine Similarity Matching**: Finds the best matching FAQ answer based on user query [web:9]
- **Confidence Scoring**: Shows how confident the chatbot is about each match
- **Expandable FAQ Dataset**: Easy to add new Q&A pairs to the CSV file

## Project Structure
```
university_faq_chatbot/
├── chatbot.py           # Main interactive chatbot application
├── test_chatbot.py      # Automated testing script
├── faq_dataset.csv      # FAQ dataset with Question and Answer columns
└── README.md            # This file
```

## Installation

### Prerequisites
- Python 3.10 or higher
- Windows/Mac/Linux

### Setup Steps
1. Create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install dependencies:
   ```
   pip install nltk scikit-learn pandas
   ```

3. Download NLTK data:
   ```
   python -m nltk.downloader punkt punkt_tab stopwords wordnet averaged_perceptron_tagger
   ```

## Usage

### Interactive Chatbot
Run the interactive chatbot:
```
python chatbot.py
```

Example interaction:
```
You: What is the admission fee?
Chatbot: Admission fee is ₹5000.
(Confidence: 73.24%)
```

### Automated Testing
Run the test script to evaluate chatbot performance:
```
python test_chatbot.py
```

## Technical Details

### Text Preprocessing Pipeline [web:10]
1. Convert text to lowercase
2. Tokenize into individual words
3. Remove common stopwords (the, is, and, etc.)
4. Lemmatize words to base forms (running → run)

### Similarity Computation [web:2][web:9]
1. Convert all FAQ questions to TF-IDF vectors
2. Convert user query to TF-IDF vector
3. Calculate cosine similarity between query and all questions
4. Return answer with highest similarity score

### Confidence Threshold
- Similarity score >= 0.1: Return matching answer
- Similarity score < 0.1: Return "Answer not found" message

## Dataset Format
The `faq_dataset.csv` file contains two columns:
- **Question**: Student query
- **Answer**: Response from university

Example:
```
"How much is the admission fee?","Admission fee is ₹5000."
"When will exams start?","Exams will begin in December as per the academic calendar."
```

## Future Enhancements
- BERT embeddings for better semantic understanding
- Multi-language support for international students
- Web deployment using Flask or Streamlit
- Integration with Telegram/WhatsApp bots
- Feedback mechanism to improve answer relevance

## Technologies Used
- **NLTK**: Natural Language Toolkit for text preprocessing [web:10]
- **Scikit-learn**: Machine learning library for TF-IDF and cosine similarity [web:2]
- **Pandas**: Data manipulation for CSV handling
- **Python 3.10**: Programming language

## Author
Created as part of a university FAQ chatbot assignment.

## License
Educational use only.