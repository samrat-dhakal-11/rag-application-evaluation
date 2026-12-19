import json
from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric,AnswerRelevancyMetric
from src.generator import generate

load_dotenv()

GOLDEN_PATH="goldens/faithfulness_dataset.json"
JUDGE_LLM="gpt-5.4-mini"
THREASHOLD=0.7

test_case=[]

with open (GOLDEN_PATH,encoding="utf-8") as f:
    golden=json.load(f)

for g in golden:
    question=g['query']
    retrived_context=g['ideal_context']
    answer=generate(question,retrived_context)
    
    test_case.append(
        LLMTestCase(
            input=question,
            actual_output=answer,
            retrieval_context=retrived_context,
        )
    )
    
metrics=[
    FaithfulnessMetric(threshold=THREASHOLD,model=JUDGE_LLM,include_reason=True),
    AnswerRelevancyMetric(threshold=THREASHOLD,model=JUDGE_LLM,include_reason=True)  
]

evaluate(test_cases=test_case,metrics=metrics)