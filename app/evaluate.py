import json
import re
from pathlib import Path
import csv
from generation import answer_question, get_generator
from retrieval import retrieve_and_rerank

def llm_judge_score(system_prompt: str, user_content: str) -> float:
    """Helper function to get a numerical score from the local LLM judge."""
    generator = get_generator()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]
    # Keep max_new_tokens small since we only want a number
    out = generator(messages, max_new_tokens=30, do_sample=False)
    response = out[0]["generated_text"][-1]["content"].strip()
    
    # Try to find a decimal or integer score in the response
    match = re.search(r"0?\.\d+|1\.0|[0-1]", response)
    if match:
        return float(match.group())
    return 0.5  # Fallback baseline score if parsing fails

def compute_metrics(question: str, expected_output: str, context: str, answer: str):
    """Computes Faithfulness, Answer Relevancy, and Contextual Recall using the local LLM."""
    
    # 1. Faithfulness Prompt (Generation Check)
    faithfulness_system = (
        "You are an exact evaluation judge. Rate the FAITHFULNESS of the actual answer based ONLY on the provided context. "
        "Does the answer contain information NOT found in the context? If yes, give a low score. "
        "Output ONLY a single floating-point number between 0.0 (completely hallucinated) and 1.0 (completely faithful)."
    )
    faithfulness_user = f"Context:\n{context}\n\nActual Answer:\n{answer}"
    faithfulness_score = llm_judge_score(faithfulness_system, faithfulness_user)

    # 2. Answer Relevancy Prompt (Generation Check)
    relevancy_system = (
        "You are an evaluation judge. Rate the RELEVANCY of the answer to the user's question. "
        "Does the answer directly address what was asked? "
        "Output ONLY a single floating-point number between 0.0 (not relevant) and 1.0 (highly relevant)."
    )
    relevancy_user = f"Question:\n{question}\n\nActual Answer:\n{answer}"
    relevancy_score = llm_judge_score(relevancy_system, relevancy_user)

    # 3. Contextual Recall Prompt (Retrieval Check)
    recall_system = (
        "You are an objective evaluation judge. Rate the CONTEXTUAL RECALL of the retrieved context. "
        "Does the provided retrieved context contain all the necessary facts and information to produce the expected correct answer? "
        "Output ONLY a single floating-point number between 0.0 (context is completely missing the required info) and 1.0 (context contains all required info)."
    )
    recall_user = f"Expected Correct Answer:\n{expected_output}\n\nRetrieved Context:\n{context}"
    recall_score = llm_judge_score(recall_system, recall_user)

    return faithfulness_score, relevancy_score, recall_score

def run_evaluation_loop():
    print("--- Starting RAG Metric Evaluation ---")
    
    dataset_path = Path("app/golden_dataset.json")
    if not dataset_path.exists():
        dataset_path = Path(".cache/golden_dataset.json")
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        golden_records = json.load(f)
        
    # 1. Create a list to hold all our row data
    all_results = []
        
    for i, record in enumerate(golden_records):
        question = record["input"]
        expected_output = record["expected_output"]
        
        print(f"\n========== Test Case {i+1} ==========")
        print(f"Question : {question}")
        
        top_chunks = retrieve_and_rerank(question)
        context_string = "\n\n".join(chunk.page_content for chunk in top_chunks)
        
        actual_answer = answer_question(question)
        print(f"Actual Answer: {actual_answer}")
        
        print("\n⚖️ Computing pipeline evaluation metrics...")
        faithfulness, relevancy, recall = compute_metrics(question, expected_output, context_string, actual_answer)
        
        print(f"📊 [METRIC] Faithfulness Score: {faithfulness:.2f}")
        print(f"📊 [METRIC] Answer Relevancy:   {relevancy:.2f}")
        print(f"📊 [METRIC] Contextual Recall:  {recall:.2f}")
        print("=" * 45)
        
        # 2. Save this specific test case's data to our list
        all_results.append({
            "Test Case": i + 1,
            "Question": question,
            "Expected Answer": expected_output,
            "Actual Answer": actual_answer,
            "Faithfulness": round(faithfulness, 2),
            "Relevancy": round(relevancy, 2),
            "Recall": round(recall, 2)
        })

    # 3. Once the loop is done, write the whole list to a CSV file!
    csv_filename = "rag_evaluation_results.csv"
    
    # We open the file in "w" (write) mode
    with open(csv_filename, mode="w", newline="", encoding="utf-8") as file:
        # Get the column headers from the keys of our first dictionary
        headers = all_results[0].keys()
        writer = csv.DictWriter(file, fieldnames=headers)
        
        writer.writeheader()
        writer.writerows(all_results)
        
    print(f"\n✅ All done! Results saved to '{csv_filename}' in your project folder.")

if __name__ == "__main__":
    run_evaluation_loop()