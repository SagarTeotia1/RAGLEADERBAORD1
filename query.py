import os
import json
import time
import asyncio
from typing import List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings
import google.generativeai as genai
from dotenv import load_dotenv
from tqdm import tqdm


@dataclass
class Config:
	persist_dir: str
	collection_name: str
	model: str
	batch_size: int
	max_workers: int
	embedding_batch_size: int

def load_config() -> Config:
	load_dotenv(override=True)
	persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
	collection_name = os.getenv("COLLECTION_NAME", "mock_dataset_v1")
	api_key = os.getenv("GEMINI_API_KEY")
	if not api_key:
		raise RuntimeError("GEMINI_API_KEY not set. Create .env with GEMINI_API_KEY=<key>.")
	genai.configure(api_key=api_key)
	return Config(
		persist_dir=persist_dir,
		collection_name=collection_name,
		model="text-embedding-004",
		batch_size=int(os.getenv("QUERY_BATCH_SIZE", "10")),
		max_workers=int(os.getenv("MAX_WORKERS", "5")),
		embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "20"))
	)


def embed_query(text: str, model: str) -> List[float]:
	"""Embed a single query with retry logic"""
	max_retries = 3
	for attempt in range(max_retries):
		try:
			resp = genai.embed_content(model=model, content=text)
			return resp["embedding"] if isinstance(resp, dict) else resp.embedding
		except Exception as e:
			if attempt == max_retries - 1:
				print(f"Failed to embed query after {max_retries} attempts: {e}")
				# Return zero vector as fallback
				return [0.0] * 768
			time.sleep(0.5 * (2 ** attempt))  # Exponential backoff

def embed_queries_batch(texts: List[str], model: str) -> List[List[float]]:
	"""Embed multiple queries in batch for better performance"""
	if not texts:
		return []
	
	try:
		# Try batch embedding first
		responses = genai.embed_content(
			model=model, 
			content=texts,
			task_type="retrieval_query"
		)
		if isinstance(responses, list):
			return [resp["embedding"] if isinstance(resp, dict) else resp.embedding for resp in responses]
		else:
			raise NotImplementedError("Batch not supported")
	except Exception:
		# Fallback to concurrent individual calls
		return embed_queries_concurrent(texts, model)

def embed_queries_concurrent(texts: List[str], model: str) -> List[List[float]]:
	"""Concurrent individual embedding calls"""
	def embed_single(text: str) -> List[float]:
		return embed_query(text, model)
	
	embeddings: List[List[float]] = []
	
	with ThreadPoolExecutor(max_workers=min(5, len(texts))) as executor:
		future_to_text = {executor.submit(embed_single, text): text for text in texts}
		
		# Maintain order
		text_to_embedding = {}
		for future in as_completed(future_to_text):
			text = future_to_text[future]
			try:
				embedding = future.result()
				text_to_embedding[text] = embedding
			except Exception as e:
				print(f"Error processing query: {e}")
				text_to_embedding[text] = [0.0] * 768
		
		# Return embeddings in original order
		for text in texts:
			embeddings.append(text_to_embedding[text])
	
	return embeddings


def unique_top_docnames(results, top_k: int = 5) -> List[str]:
	"""Extract unique document names from query results"""
	doc_names: List[str] = []
	for meta in results.get("metadatas", [[]])[0]:
		name = meta.get("doc_name")
		if name and name not in doc_names:
			doc_names.append(name)
			if len(doc_names) == top_k:
				break
	return doc_names

def process_query_batch(batch_data: Tuple[List[Dict[str, Any]], Any, str, int]) -> List[Dict[str, Any]]:
	"""Process a batch of queries concurrently"""
	queries, collection, model, top_k = batch_data
	results = []
	
	# Extract query texts
	query_texts = [q["query"] for q in queries]
	
	# Embed all queries in the batch
	embeddings = embed_queries_batch(query_texts, model)
	
	# Process each query
	for i, (query, embedding) in enumerate(zip(queries, embeddings)):
		try:
			# Query the collection
			res = collection.query(
				query_embeddings=[embedding], 
				n_results=50, 
				include=["metadatas"]
			)
			
			# Get top documents
			top_docs = unique_top_docnames(res, top_k=top_k)
			
			# Create result
			result = {
				"query_num": query["query_num"],
				"query": query["query"],
				"response": top_docs
			}
			results.append(result)
			
		except Exception as e:
			print(f"Error processing query {query.get('query_num', 'unknown')}: {e}")
			# Add error result
			results.append({
				"query_num": query["query_num"],
				"query": query["query"],
				"response": [],
				"error": str(e)
			})
	
	return results


def main():
	cfg = load_config()
	client = chromadb.PersistentClient(path=cfg.persist_dir, settings=Settings(anonymized_telemetry=False))
	collection = client.get_or_create_collection(name=cfg.collection_name, metadata={"hnsw:space": "cosine"})

	queries_path = os.getenv("QUERIES_PATH", "./Queries.json")
	if not os.path.exists(queries_path):
		raise FileNotFoundError(f"Queries.json not found at {queries_path}")

	with open(queries_path, "r", encoding="utf-8") as f:
		queries = json.load(f)

	# Filter valid queries
	valid_queries = []
	for item in queries:
		qnum = str(item.get("query_num"))
		qtext = str(item.get("query", "")).strip()
		if qnum and qtext:
			valid_queries.append({"query_num": qnum, "query": qtext})

	print(f"Processing {len(valid_queries)} queries with concurrent batching...")
	start_time = time.time()

	# Process queries in batches
	all_results = []
	batch_size = cfg.batch_size
	
	# Create batches
	batches = []
	for i in range(0, len(valid_queries), batch_size):
		batch = valid_queries[i:i + batch_size]
		batches.append((batch, collection, cfg.model, 5))

	# Process batches concurrently
	with ThreadPoolExecutor(max_workers=cfg.max_workers) as executor:
		# Submit all batches
		future_to_batch = {executor.submit(process_query_batch, batch_data): i for i, batch_data in enumerate(batches)}
		
		# Process completed batches with progress bar
		pbar = tqdm(total=len(batches), desc="Processing batches", unit="batch")
		for future in as_completed(future_to_batch):
			batch_idx = future_to_batch[future]
			try:
				batch_results = future.result()
				all_results.extend(batch_results)
				pbar.update(1)
			except Exception as e:
				print(f"Error processing batch {batch_idx}: {e}")
				pbar.update(1)
		pbar.close()

	# Write results to files
	print("Writing results to files...")
	for result in tqdm(all_results, desc="Writing files", unit="file"):
		qnum = result["query_num"]
		out_obj = {"query": result["query"], "response": result["response"]}
		if "error" in result:
			out_obj["error"] = result["error"]
		
		with open(f"query_{qnum}.json", "w", encoding="utf-8") as outf:
			json.dump(out_obj, outf, ensure_ascii=False, indent=2)
		print(f"Wrote query_{qnum}.json")

	# Performance summary
	total_time = time.time() - start_time
	avg_time_per_query = total_time / len(valid_queries) if valid_queries else 0
	
	print(f"\n{'='*50}")
	print(f"Query processing complete!")
	print(f"Total queries processed: {len(valid_queries)}")
	print(f"Total time: {total_time:.2f} seconds")
	print(f"Average time per query: {avg_time_per_query:.2f} seconds")
	print(f"Queries per second: {len(valid_queries) / total_time:.2f}")
	print(f"{'='*50}")


if __name__ == "__main__":
	main()
