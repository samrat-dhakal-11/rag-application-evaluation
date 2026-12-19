import json
from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric,AnswerRelevancyMetric,ContextualRelevancyMetric
from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH="goldens/faithfulness_dataset.json"
JUDGE_LLM="gpt-5.4-mini"
THREASHOLD=0.7


test_case=[]
rag=RagPipeline()

with open (GOLDEN_PATH,encoding="utf-8") as f:
    golden=json.load(f)

for g in golden:
    question=g['query']
    rag_result=rag.invoke(question)
    retrived_context=rag_result['context']
    answer=rag_result['answer']
    
    test_case.append(
        LLMTestCase(
            input=question,
            actual_output=answer,
            retrieval_context=retrived_context,
        )
    )
    
metrics=[
    ContextualRelevancyMetric(threshold=THREASHOLD,model=JUDGE_LLM,include_reason=True),
    FaithfulnessMetric(threshold=THREASHOLD,model=JUDGE_LLM,include_reason=True),
    AnswerRelevancyMetric(threshold=THREASHOLD,model=JUDGE_LLM,include_reason=True), 
]

evaluate(test_cases=test_case,metrics=metrics)