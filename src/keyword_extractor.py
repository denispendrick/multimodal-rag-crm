"""Enhanced keyword extraction for CRM documents"""
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

class KeywordExtractor:
    def __init__(self, llm):
        self.llm = llm
        self.keyword_prompt = PromptTemplate(
            input_variables=["text"],
            template="""Extract keywords from CRM text.
            Focus on: customers, products, issues.
            Text: {text}
            Keywords:"""
        )
