import os,json
from typing import List
from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.test_case.llm_test_case import RetrievedContextData
from deepeval.metrics import ContextualRecallMetric,ContextualPrecisionMetric
from src.reranker import RerankingRetriever


load_dotenv()

GOLDEN_PATH="goldens/retriever_goldens.json"
JUDGE_LLM="gpt-5.4-mini"
THREASHOLD=0.7

with open(GOLDEN_PATH,encoding="utf-8") as f:
    golden=json.load(f)
    
retriver=RerankingRetriever()
test_case=[]

for g in golden:
    question=g['query']
    retrieved=retriver.invoke(question)
    retrieval_context: List[str | RetrievedContextData] | None=[doc.page_content for doc in retrieved]
    
    test_case.append(
        LLMTestCase(
            input=question,
            expected_output=g['ideal_answer'],
            retrieval_context=retrieval_context,  
            actual_output="(generator not evaluator in this run)"
            
        )
    )
    
metrics=[
    ContextualRecallMetric(threshold=THREASHOLD, model=JUDGE_LLM, include_reason=True),
    ContextualPrecisionMetric(threshold=THREASHOLD, model=JUDGE_LLM, include_reason=True),
]

evaluate(
    test_cases=test_case,
    metrics=metrics,
    hyperparameters={
        "retriver":"reranker",
        "embedding_model":"text-embediing-3-large",
        "chunk_size":1000,
        "chunk_overlap":150,
        "top_K":5,
        "judge_model":JUDGE_LLM,
        "golden_set":GOLDEN_PATH,
    }
    )