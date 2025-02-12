import os
import re
import gensim
import pickle
import ebooklib
from ebooklib import epub
import pandas as pd

import nltk
from nltk.stem import WordNetLemmatizer  
from nltk.corpus import words, stopwords, names  

from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

nltk.download('words')
nltk.download('stopwords')
nltk.download('wordnet')

def clean_text(item):
    content = item.get_content().decode('utf-8')
    content = re.sub('<[^<]+?>', '', content)
    content = re.sub('\\s+', ' ', content)
    content = re.sub('\\n', ' ', content)
    content = re.sub('&#13;', ' ', content)
    return content

def read_epub_book(epub_file, ID):
    book = epub.read_epub(epub_file)
    text = ""
    
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        content = clean_text(item)

        text += content
    
    book_item = {'text':text, 'bookID':ID}
    
    return book_item

def read_epub_sentences(epub_file, ID):
    book = epub.read_epub(epub_file)
    sentences = []
    
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        content = clean_text(item)
        
        split_sentences = re.split(r'(?<=[.!?])\s+', content.strip())
        sentences.extend(split_sentences)
    
    sentences = [{'paragraph':sentences[i], 'nr':i, 'bookID':ID} for i in range(len(sentences))]
    
    return sentences[1:-1]

def merge_strings_until_limit(strings, min_length, max_length, test_for_max = 0):
    merged_string = ""
    merged_strings = []
    
    for s in strings:
        if len(merged_string) <= min_length:
            merged_string += s
        
        elif len(merged_string) > max_length and test_for_max<5:
                splitParagraph = merged_string.split('.')
                splitParagraphRePoint = []
                for sp in splitParagraph:
                    splitParagraphRePoint.append(sp+'.')
                
                merged = merge_strings_until_limit(splitParagraphRePoint, min_length, max_length, test_for_max+1)
                merged_strings.extend(merged)
                merged_string = s
        else:
            merged_strings.append(merged_string)
            merged_string = s
    
    if merged_string:
        merged_strings.append(merged_string)
    
    return merged_strings

def read_epub_paragraphs(epub_file, ID):
    book = epub.read_epub(epub_file)
    paragraphs = []
    
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        content = item.get_content().decode('utf-8')
        content = re.sub('<[^<]+?>', '', content)
        content = re.sub('\\s+', ' ', content)
        content = re.sub('\\n', ' ', content)
        
        paragraphs.extend(content.strip().split("&#13;"))
    
    paragraphs = merge_strings_until_limit(paragraphs, 200, 1000)
    paragraphs = [{'paragraph':paragraphs[i], 'nr':i, 'bookID':ID} for i in range(len(paragraphs))]
    
    return paragraphs[1:-1]

ENGLISH_WORDS = set(words.words())

def is_english_word(word):
    # Initialize the Enchant English dictionary
    return (word.lower() in ENGLISH_WORDS)

def preprocess(paragraphs):
    processed_docs = []
    lemmatizer = WordNetLemmatizer()
    STOP_WORDS = set(stopwords.words("english"))
    for i in paragraphs:
        try:
            text = i['paragraph'] if isinstance(i, dict) and 'paragraph' in i else str(i)
            words = gensim.utils.simple_preprocess(text, min_len = 3, deacc=True)
            lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
            filtered_words = [word for word in lemmatized_words if ((word not in STOP_WORDS) and is_english_word(word))]
            processed_doc = " ".join(filtered_words)  
            processed_docs.append(processed_doc)
        
        except Exception as e:
            print(f"Error: {e}")
            continue

    return processed_docs

def save_pickle(processed_docs, pkl_name):
    with open(f"{pkl_name}.pkl", 'wb') as f:  
        pickle.dump(processed_docs, f)

def open_pickle(pkl_name):
    with open(f"{pkl_name}.pkl", 'rb') as f: 
        loaded_data = pickle.load(f)
    return loaded_data

def w2v_train(processed_docs):
    tokenized_sentences = [word_tokenize(sentence.lower()) for sentence in processed_docs]
    w2v_model = Word2Vec(sentences=tokenized_sentences, vector_size=50, window=3, min_count=5, workers=4)
    return w2v_model

def w2v_similar_words(word,w2v_model,topn=10):
    word = word.lower()
    if word not in w2v_model.wv:
        print(f"Word '{word}' not found in vocabulary.")
        print("Available words:", list(w2v_model.wv.index_to_key)[:50])
        return []

    similar_words = w2v_model.wv.most_similar(word, topn=topn)
    print(f"Words similar to '{word}': {similar_words}")
    return similar_words

def w2v_save(w2v_model, model_name="word2vec.model"):
    w2v_model.save(model_name)

def w2v_open(model_name="word2vec.model"):
    w2v_model = Word2Vec.load(model_name)

def get_top_words(input_csv, output_csv, w2v_model, topn=10):
    df = pd.read_csv(input_csv, usecols=[0], encoding="ISO-8859-1")
    gods_name = df.columns[0] 
    words = df[gods_name].tolist() 

    results = []  

    for word in words:
        try:
            similar_words = [w[0] for w in w2v_similar_words(word, w2v_model, topn=topn)]  
        except Exception as e:
            print(f"failed to get top words of {word} Error: {e}")
            similar_words = ["None"] * topn  
        results.append([word] + similar_words)
    output_df = pd.DataFrame(results, columns=[gods_name] + [f"Similar_{i+1}" for i in range(topn)])

    output_df.to_csv(output_csv, index=False)
    print(f"get top words successfully, saved to {output_csv}")

    