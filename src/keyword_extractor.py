"""Keyword extraction for CRM documents"""
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

class KeywordExtractor:
    def __init__(self, llm):
        self.llm = llm
        self.keyword_prompt = PromptTemplate(
            input_variables=["text"],
            template="Extract keywords from: {text}"
        )
    
    def extract_keywords(self, text):
        """Extract keywords from text"""
        return []
    
    def extract_entities(self, text):
        """Extract entities for graph"""
        return {}
