#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from nltk.corpus import stopwords, words
from nltk.stem import WordNetLemmatizer, PorterStemmer
import gensim

# 初始化全局单词集合和停用词
ENGLISH_WORDS = set(words.words())
STOP_WORDS = set(stopwords.words("english"))

def preprocess_paragraphs(paragraphs):
    """
    对段落列表中的每个段落进行预处理，包括：
    - 移除标点符号
    - 词形还原
    - 移除停用词
    - 词干提取
    - 检查单词是否为英语单词

    参数：
        paragraphs (list): 段落字典列表，每个段落为 {'paragraph': 段落文本, 'nr': 段落编号, 'bookID': 书籍ID}

    返回：
        list: 处理后的段落列表
    """
    lemmatizer = WordNetLemmatizer()
    processed_paragraphs = []

    for entry in paragraphs:
        paragraph = entry['paragraph']  # 获取段落文本

        # 提取单词并移除标点符号
        words_in_paragraph = gensim.utils.simple_preprocess(paragraph, min_len=3, deacc=True)

        # 词形还原和移除非英语单词
        lemmatized_words = [lemmatizer.lemmatize(word) for word in words_in_paragraph if word.lower() in ENGLISH_WORDS]

        # 移除停用词
        filtered_words = [word for word in lemmatized_words if word not in STOP_WORDS]

        # 合并为处理后的文本
        processed_doc = " ".join(filtered_words)

        # 添加到处理后的段落列表
        processed_paragraphs.append(processed_doc)

    return processed_paragraphs

# 示例调用
# 假设 paragraphs 是提取的段落字典列表
# processed_paragraphs = preprocess_paragraphs(paragraphs)
# print(processed_paragraphs[:5])  # 打印前 5 个处理后的段落

